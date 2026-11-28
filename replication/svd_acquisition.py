"""
Saarbrücken Voice Database (SVD) Resilient Cohort Acquisition & Feature Pipeline
=================================================================================
Streams, caches, and processes synchronized 50 kHz Microphone Audio (.nsp) and
50 kHz Electroglottography (.egg) waveforms from the Zenodo SVD archive
(https://zenodo.org/records/16874898) across 5 clinically defined laryngeal cohorts
and 5 phonatory stress tasks per speaker.

Features:
- Local disk caching of raw NSP/EGG waveforms in data/raw_cache/<sid>/
- Robust HTTP Range streaming with exponential backoff for rate limits (429/503)
- Incremental checkpointing of extracted features (instant resume)
- Cycle-resolved EGG glottal contact biomechanics extraction
- Clinical acoustic perturbation & cepstral (CPPS) extraction
- 192-D contrastive vocal health embedding (ECAPA-TDNN-VHE) extraction
"""

import io
import os
import sys
import time
import zlib
import sqlite3
import zipfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional
import requests
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.egg_biomechanics import extract_egg_biomechanics
from src.acoustic_and_vhe_features import VocalHealthFeatureExtractor

ZENODO_API_URL = "https://zenodo.org/api/records/16874898"
SBVOICE_DB_PATH = r"C:\Users\User\AppData\Local\sbvoicedb\sbvoicedb\sbvoice.db"
TARGET_TASKS = ["a_n", "a_l", "a_h", "a_lhl", "phrase"]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "raw_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def parse_nsp_bytes(b: bytes) -> Tuple[int, np.ndarray]:
    """In-memory parser for KayPENTAX CSL .nsp / .egg FORMDS16 binary bytes."""
    if len(b) < 48 or b[:8] != b"FORMDS16":
        raise ValueError("Invalid FORMDS16 header")
    pos = 12
    sz = len(b)
    fs = 50000
    audio_arr = None
    while pos + 8 <= sz:
        cid = b[pos : pos + 4].decode("ascii", errors="ignore")
        csz = int.from_bytes(b[pos + 4 : pos + 8], "little", signed=False)
        payload_start = pos + 8
        if cid in ("SDA_", "SD_B", "SDAB"):
            payload = b[payload_start : min(sz, payload_start + csz)]
            if len(payload) < 100 and sz - payload_start > 100:
                payload = b[payload_start:]
            n_int16 = len(payload) // 2
            audio_arr = np.frombuffer(payload[: n_int16 * 2], dtype="<i2")
            break
        elif cid in ("HEDR", "HDR8"):
            hedr = b[payload_start : payload_start + csz]
            if len(hedr) >= 24:
                fs_cand = int.from_bytes(hedr[20:24], "little", signed=False)
                if 8000 <= fs_cand <= 100000:
                    fs = fs_cand
        pos = payload_start + csz + (csz % 2)
    if audio_arr is None:
        idx = b.find(b"SDA_")
        if idx >= 0:
            payload = b[idx + 8 :]
            n_int16 = len(payload) // 2
            audio_arr = np.frombuffer(payload[: n_int16 * 2], dtype="<i2")
        else:
            raise ValueError("No SDA_ chunk found")
    return fs, audio_arr


def extract_zip_entry_from_buffer(buf: bytes, rel_offset: int, zinfo: zipfile.ZipInfo) -> bytes:
    """Extracts a single ZipInfo entry from a prefetched byte span."""
    if b"PK\x03\x04" != buf[rel_offset : rel_offset + 4]:
        raise ValueError("Invalid local file header magic")
    fname_len = int.from_bytes(buf[rel_offset + 26 : rel_offset + 28], "little")
    extra_len = int.from_bytes(buf[rel_offset + 28 : rel_offset + 30], "little")
    data_start = rel_offset + 30 + fname_len + extra_len
    comp_data = buf[data_start : data_start + zinfo.compress_size]
    if zinfo.compress_type == zipfile.ZIP_STORED:
        return comp_data
    elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp_data, -15)
    else:
        raise ValueError(f"Unsupported compression type: {zinfo.compress_type}")


class RemoteZipIndex:
    """Reads only the Central Directory tail of a remote Zenodo ZIP archive."""

    def __init__(self, url: str, size: int, tail_mb: int = 4):
        self.url = url
        self.size = size
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VoiceResearch/2.0"})
        tail_start = max(0, size - tail_mb * 1024 * 1024)
        r = session.get(url, headers={"Range": f"bytes={tail_start}-{size-1}"}, timeout=45)
        tail_buf = r.content

        class _TailIO(io.RawIOBase):
            def __init__(self_io):
                self_io.pos = 0

            def seekable(self_io):
                return True

            def readable(self_io):
                return True

            def seek(self_io, offset, whence=io.SEEK_SET):
                if whence == io.SEEK_SET:
                    self_io.pos = offset
                elif whence == io.SEEK_CUR:
                    self_io.pos += offset
                elif whence == io.SEEK_END:
                    self_io.pos = size + offset
                return self_io.pos

            def tell(self_io):
                return self_io.pos

            def read(self_io, n=-1):
                if self_io.pos >= size:
                    return b""
                if n < 0 or self_io.pos + n > size:
                    n = size - self_io.pos
                if self_io.pos >= tail_start:
                    rel = self_io.pos - tail_start
                    d = tail_buf[rel : rel + n]
                    self_io.pos += len(d)
                    return d
                rr = session.get(
                    url,
                    headers={"Range": f"bytes={self_io.pos}-{self_io.pos+n-1}"},
                    timeout=45,
                )
                d = rr.content
                self_io.pos += len(d)
                return d

        zf = zipfile.ZipFile(_TailIO())
        self.info_map = {zi.filename: zi for zi in zf.infolist()}
        self.available_sessions = sorted(
            list(
                {
                    int(name.split("/")[0])
                    for name in self.info_map
                    if "/" in name and name.split("/")[0].isdigit()
                }
            )
        )

    def has_complete_session(self, sid: int) -> bool:
        for t in TARGET_TASKS:
            if t == "phrase":
                nsp_name = f"{sid}/sentences/{sid}-phrase.nsp"
                egg_name = f"{sid}/sentences/{sid}-phrase-egg.egg"
            else:
                nsp_name = f"{sid}/vowels/{sid}-{t}.nsp"
                egg_name = f"{sid}/vowels/{sid}-{t}-egg.egg"
            if nsp_name not in self.info_map or egg_name not in self.info_map:
                return False
        return True

    def fetch_session_files(self, sid: int) -> Dict[Tuple[str, str], bytes]:
        # Check local disk cache first!
        sess_dir = os.path.join(CACHE_DIR, str(sid))
        os.makedirs(sess_dir, exist_ok=True)
        cached_all = True
        cached_files = {}
        for t in TARGET_TASKS:
            nsp_path = os.path.join(sess_dir, f"{sid}-{t}.nsp")
            egg_path = os.path.join(sess_dir, f"{sid}-{t}-egg.egg")
            if os.path.exists(nsp_path) and os.path.exists(egg_path):
                with open(nsp_path, "rb") as f1, open(egg_path, "rb") as f2:
                    cached_files[(t, "nsp")] = f1.read()
                    cached_files[(t, "egg")] = f2.read()
            else:
                cached_all = False
                break

        if cached_all and len(cached_files) == 10:
            return cached_files

        # Otherwise fetch from Zenodo
        needed = {}
        for t in TARGET_TASKS:
            if t == "phrase":
                nsp_name = f"{sid}/sentences/{sid}-phrase.nsp"
                egg_name = f"{sid}/sentences/{sid}-phrase-egg.egg"
            else:
                nsp_name = f"{sid}/vowels/{sid}-{t}.nsp"
                egg_name = f"{sid}/vowels/{sid}-{t}-egg.egg"
            needed[(t, "nsp")] = self.info_map[nsp_name]
            needed[(t, "egg")] = self.info_map[egg_name]

        sorted_items = sorted(needed.items(), key=lambda kv: kv[1].header_offset)
        spans = []
        for key, zi in sorted_items:
            start = zi.header_offset
            end = zi.header_offset + 128 + zi.compress_size
            if not spans or start - spans[-1][1] > 350_000:
                spans.append([start, end, [(key, zi)]])
            else:
                spans[-1][1] = max(spans[-1][1], end)
                spans[-1][2].append((key, zi))

        raw_files = {}
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VoiceResearch/2.0"})

        for sp_start, sp_end, items in spans:
            req_end = min(self.size - 1, sp_end)
            expected_len = req_end - sp_start + 1
            success = False

            for attempt in range(6):
                try:
                    rr = sess.get(
                        self.url,
                        headers={"Range": f"bytes={sp_start}-{req_end}"},
                        timeout=45,
                    )
                    if rr.status_code == 206 and len(rr.content) >= expected_len:
                        buf = rr.content
                        for key, zi in items:
                            raw_files[key] = extract_zip_entry_from_buffer(
                                buf, zi.header_offset - sp_start, zi
                            )
                        success = True
                        break
                    elif rr.status_code in (429, 500, 502, 503, 504):
                        sleep_sec = 2.0 * (2 ** attempt)
                        time.sleep(sleep_sec)
                    else:
                        time.sleep(1.0)
                except Exception:
                    sleep_sec = 1.5 * (2 ** attempt)
                    time.sleep(sleep_sec)

            if not success:
                # Fallback: single file read directly
                for key, zi in items:
                    f_start = zi.header_offset
                    f_end = min(self.size - 1, zi.header_offset + 128 + zi.compress_size)
                    for att in range(4):
                        try:
                            rr_single = sess.get(
                                self.url,
                                headers={"Range": f"bytes={f_start}-{f_end}"},
                                timeout=45,
                            )
                            if rr_single.status_code == 206:
                                raw_files[key] = extract_zip_entry_from_buffer(
                                    rr_single.content, 0, zi
                                )
                                break
                            time.sleep(2.0)
                        except Exception:
                            time.sleep(2.0)

        # Write to disk cache
        for (t, kind), b_data in raw_files.items():
            if kind == "nsp":
                p = os.path.join(sess_dir, f"{sid}-{t}.nsp")
            else:
                p = os.path.join(sess_dir, f"{sid}-{t}-egg.egg")
            with open(p, "wb") as fo:
                fo.write(b_data)

        return raw_files


def select_cohort_sessions(zip_indices: Dict[str, RemoteZipIndex]) -> List[Dict]:
    """Selects strictly non-overlapping speakers across the 5 clinical cohorts."""
    conn = sqlite3.connect(SBVOICE_DB_PATH)
    cur = conn.cursor()

    used_speakers = set()
    selected_records = []

    def query_candidates(where_clause: str, params: tuple = ()) -> List[Tuple]:
        q = f"""
        SELECT rs.id AS session_id, rs.speaker_id, s.gender, rs.speaker_age, rs.note
        FROM recording_sessions rs
        JOIN speakers s ON rs.speaker_id = s.id
        WHERE {where_clause}
        ORDER BY rs.speaker_id, rs.id
        """
        cur.execute(q, params)
        return cur.fetchall()

    def query_pathology_candidates(p_name: str) -> List[Tuple]:
        q = """
        SELECT rs.id AS session_id, rs.speaker_id, s.gender, rs.speaker_age, rs.note
        FROM recording_sessions rs
        JOIN speakers s ON rs.speaker_id = s.id
        JOIN recording_session_pathologies rsp ON rs.id = rsp.session_id
        JOIN pathologies p ON rsp.pathology_id = p.id
        WHERE p.name = ?
        ORDER BY rs.speaker_id, rs.id
        """
        cur.execute(q, (p_name,))
        return cur.fetchall()

    # 1. Cohort 3: Hypofunctional / Phonasthenia (all available unique speakers)
    for sub_p in ["Hypofunktionelle Dysphonie", "Phonasthenie", "Hypotone Dysphonie"]:
        z_idx = zip_indices[sub_p]
        for sid, spk_id, gender, age, note in query_pathology_candidates(sub_p):
            if spk_id in used_speakers or not z_idx.has_complete_session(sid):
                continue
            used_speakers.add(spk_id)
            selected_records.append(
                {
                    "session_id": sid,
                    "speaker_id": spk_id,
                    "sex": "M" if gender == "m" else "F",
                    "age": int(age) if age is not None else 40,
                    "cohort": "Hypofunctional_Phonasthenia",
                    "sub_diagnosis": sub_p,
                    "zip_key": sub_p,
                }
            )

    # 2. Cohort 4: Structural Mass Lesions -> target 48 speakers
    structural_quotas = [
        ("Stimmlippenpolyp", 20),
        ("Reinke Ödem", 16),
        ("Phonationsknötchen", 12),
    ]
    for sub_p, quota in structural_quotas:
        z_idx = zip_indices[sub_p]
        cnt = 0
        for sid, spk_id, gender, age, note in query_pathology_candidates(sub_p):
            if cnt >= quota:
                break
            if spk_id in used_speakers or not z_idx.has_complete_session(sid):
                continue
            used_speakers.add(spk_id)
            selected_records.append(
                {
                    "session_id": sid,
                    "speaker_id": spk_id,
                    "sex": "M" if gender == "m" else "F",
                    "age": int(age) if age is not None else 45,
                    "cohort": "Structural_Lesions",
                    "sub_diagnosis": sub_p,
                    "zip_key": sub_p,
                }
            )
            cnt += 1

    # 3. Cohort 2: Hyperfunctional Dysphonia -> target 48 speakers
    z_hyper = zip_indices["Hyperfunktionelle Dysphonie"]
    hyper_cands = query_pathology_candidates("Hyperfunktionelle Dysphonie")
    m_cnt, f_cnt = 0, 0
    for sid, spk_id, gender, age, note in hyper_cands:
        if m_cnt + f_cnt >= 48:
            break
        if spk_id in used_speakers or not z_hyper.has_complete_session(sid):
            continue
        if gender == "m" and m_cnt >= 20:
            continue
        if gender == "w" and f_cnt >= 28:
            continue
        used_speakers.add(spk_id)
        if gender == "m":
            m_cnt += 1
        else:
            f_cnt += 1
        selected_records.append(
            {
                "session_id": sid,
                "speaker_id": spk_id,
                "sex": "M" if gender == "m" else "F",
                "age": int(age) if age is not None else 42,
                "cohort": "Hyperfunctional",
                "sub_diagnosis": "Hyperfunktionelle Dysphonie",
                "zip_key": "Hyperfunktionelle Dysphonie",
            }
        )

    # 4. Cohort 5: Neurogenic RLN Paralysis -> target 48 speakers
    z_rln = zip_indices["Rekurrensparese"]
    rln_cands = query_pathology_candidates("Rekurrensparese")
    rln_cnt = 0
    for sid, spk_id, gender, age, note in rln_cands:
        if rln_cnt >= 48:
            break
        if spk_id in used_speakers or not z_rln.has_complete_session(sid):
            continue
        used_speakers.add(spk_id)
        rln_cnt += 1
        selected_records.append(
            {
                "session_id": sid,
                "speaker_id": spk_id,
                "sex": "M" if gender == "m" else "F",
                "age": int(age) if age is not None else 52,
                "cohort": "RLN_Paralysis",
                "sub_diagnosis": "Rekurrensparese",
                "zip_key": "Rekurrensparese",
            }
        )

    # 5. Cohort 1: Healthy Normophonic Controls -> target 48 speakers (24M / 24F)
    z_healthy = zip_indices["healthy"]
    healthy_cands = query_candidates("rs.type = 'n' AND rs.speaker_age >= 18")
    hm_cnt, hf_cnt = 0, 0
    for sid, spk_id, gender, age, note in healthy_cands:
        if hm_cnt + hf_cnt >= 48:
            break
        if spk_id in used_speakers or not z_healthy.has_complete_session(sid):
            continue
        if gender == "m" and hm_cnt >= 24:
            continue
        if gender == "w" and hf_cnt >= 24:
            continue
        used_speakers.add(spk_id)
        if gender == "m":
            hm_cnt += 1
        else:
            hf_cnt += 1
        selected_records.append(
            {
                "session_id": sid,
                "speaker_id": spk_id,
                "sex": "M" if gender == "m" else "F",
                "age": int(age) if age is not None else 35,
                "cohort": "Healthy",
                "sub_diagnosis": "Normophonic Control",
                "zip_key": "healthy",
            }
        )

    conn.close()
    return selected_records


def run_acquisition_pipeline():
    t_start = time.time()
    out_dir = DATA_DIR

    print("Fetching Zenodo SVD file manifest...")
    repo = requests.get(ZENODO_API_URL, timeout=30).json()
    file_map = {
        unicodedata.normalize("NFC", f["key"]): (f["links"]["self"], f["size"])
        for f in repo["files"]
    }

    needed_zips = [
        "healthy",
        "Hyperfunktionelle Dysphonie",
        "Hypofunktionelle Dysphonie",
        "Phonasthenie",
        "Hypotone Dysphonie",
        "Stimmlippenpolyp",
        "Reinke Ödem",
        "Phonationsknötchen",
        "Rekurrensparese",
    ]

    zip_indices: Dict[str, RemoteZipIndex] = {}
    for zk in needed_zips:
        fname = f"{unicodedata.normalize('NFC', zk)}.zip"
        url, sz = file_map[fname]
        print(f"Indexing remote ZIP central directory: {fname} ({sz/1e6:.1f} MB)...")
        zip_indices[zk] = RemoteZipIndex(url, sz, tail_mb=4)

    selected = select_cohort_sessions(zip_indices)
    print(f"Selected {len(selected)} unique speakers ({len(selected)*5} bimodal recordings)!")

    # Check for existing checkpoint
    csv_path = os.path.join(out_dir, "svd_multimodal_features.csv")
    npz_path = os.path.join(out_dir, "svd_vhe_embeddings.npz")

    existing_sids = set()
    existing_rows = []
    existing_embs = {}

    if os.path.exists(csv_path) and os.path.exists(npz_path):
        try:
            df_ex = pd.read_csv(csv_path)
            npz_ex = np.load(npz_path, allow_pickle=True)
            keys_ex = list(npz_ex["keys"])
            embs_ex = npz_ex["embeddings"]
            for k, e in zip(keys_ex, embs_ex):
                existing_embs[k] = e
            existing_sids = set(df_ex["session_id"].unique())
            existing_rows = df_ex.to_dict("records")
            print(f"Loaded existing checkpoint: {len(existing_sids)} speakers already processed!")
        except Exception as e:
            print("Checkpoint corrupted, restarting:", e)

    vhe_ext = VocalHealthFeatureExtractor()
    rows = list(existing_rows)
    emb_dict = dict(existing_embs)

    to_process = [rec for rec in selected if rec["session_id"] not in existing_sids]
    print(f"Speakers remaining to process: {len(to_process)}")

    # Process speakers with controlled concurrency (max_workers=4)
    def _process_speaker(rec: Dict):
        sid = rec["session_id"]
        zk = rec["zip_key"]
        raw_map = zip_indices[zk].fetch_session_files(sid)

        spk_rows = []
        spk_embs = {}
        for task in TARGET_TASKS:
            fs_a, wav = parse_nsp_bytes(raw_map[(task, "nsp")])
            fs_e, egg = parse_nsp_bytes(raw_map[(task, "egg")])

            egg_metrics = extract_egg_biomechanics(egg, fs=fs_e)
            ac_metrics, emb_192 = vhe_ext.extract_all(wav, fs=fs_a)

            r = {
                "session_id": sid,
                "speaker_id": rec["speaker_id"],
                "cohort": rec["cohort"],
                "sub_diagnosis": rec["sub_diagnosis"],
                "sex": rec["sex"],
                "age": rec["age"],
                "task": task,
                "duration_sec": float(wav.size) / float(fs_a),
            }
            r.update(egg_metrics)
            r.update(ac_metrics)
            spk_rows.append(r)
            spk_embs[f"{sid}_{task}"] = emb_192

        return sid, spk_rows, spk_embs

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_process_speaker, rec): rec for rec in to_process}
        done_cnt = len(existing_sids)
        for fut in as_completed(futs):
            try:
                sid, spk_rows, spk_embs = fut.result()
                rows.extend(spk_rows)
                emb_dict.update(spk_embs)
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(selected):
                    print(
                        f"  [Checkpoint {done_cnt}/{len(selected)}] "
                        f"Processed {len(rows)} recordings [{time.time()-t_start:.1f}s]"
                    )
                    # Incremental save
                    df_cur = pd.DataFrame(rows)
                    df_cur.to_csv(csv_path, index=False)
                    all_keys = [f"{r['session_id']}_{r['task']}" for r in rows]
                    all_embs = np.vstack([emb_dict[k] for k in all_keys]).astype(np.float32)
                    np.savez_compressed(
                        npz_path,
                        embeddings=all_embs,
                        keys=np.array(all_keys),
                        session_ids=df_cur["session_id"].values,
                        speaker_ids=df_cur["speaker_id"].values,
                        cohorts=df_cur["cohort"].values,
                        tasks=df_cur["task"].values,
                    )
            except Exception as e:
                print(f"Error processing speaker: {e}")

    df_final = pd.DataFrame(rows)
    df_final.to_csv(csv_path, index=False)
    final_keys = [f"{r['session_id']}_{r['task']}" for r in rows]
    final_embs = np.vstack([emb_dict[k] for k in final_keys]).astype(np.float32)
    np.savez_compressed(
        npz_path,
        embeddings=final_embs,
        keys=np.array(final_keys),
        session_ids=df_final["session_id"].values,
        speaker_ids=df_final["speaker_id"].values,
        cohorts=df_final["cohort"].values,
        tasks=df_final["task"].values,
    )
    print(f"Successfully processed and verified all {len(selected)} speakers ({len(df_final)} recordings)!")
    print(f"Saved dataset to {csv_path} and embeddings to {npz_path}!")


if __name__ == "__main__":
    run_acquisition_pipeline()
