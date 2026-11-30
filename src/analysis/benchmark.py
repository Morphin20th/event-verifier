import json
import logging
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.nlp.embedder import TextEmbedder
from src.preprocessing.text_cleaner import clean_text
from src.settings.settings import settings
from src.storage.repositories import EventRepository, MessageRepository
from src.settings.logging_config import setup_logging

logger = logging.getLogger(__name__)


def parse_pub_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).date()


def extract_clean_text(post: dict) -> str:
    for key in ("text", "post_text_redacted", "post_text"):
        val = post.get(key)
        if isinstance(val, str) and val.strip():
            return clean_text(val)
    return ""


def load_ground_truth_posts(
    min_date: date = date(2026, 6, 28),
    max_date: date = date(2026, 10, 31),
) -> tuple[list[dict], set[str]]:
    """Load ground-truth cluster posts overlapping with main dataset date range."""
    gt_posts: list[dict] = []
    jinsa_cluster_ids: set[str] = set()

    for file_path in sorted(settings.clusters_dir.glob("*.json")):
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        cluster_id = str(data.get("cluster_id", file_path.stem))
        if data.get("jinsa_candidates"):
            jinsa_cluster_ids.add(cluster_id)

        cluster_items = []
        for post in data.get("posts", []):
            if not isinstance(post, dict):
                continue
            pub_d = parse_pub_date(post.get("published_at"))
            if pub_d is None or not (min_date <= pub_d <= max_date):
                continue
            channel = post.get("channel_name") or post.get("channel") or ""
            text = extract_clean_text(post)
            if not channel or len(text) < settings.min_text_length:
                continue
            cluster_items.append(
                {
                    "gt_cluster_id": cluster_id,
                    "channel": channel,
                    "pub_date": pub_d,
                    "text": text,
                }
            )

        if len(cluster_items) >= 2:
            gt_posts.extend(cluster_items)

    return gt_posts, jinsa_cluster_ids


def match_gt_to_db(
    gt_posts: list[dict],
    by_channel_date: dict[
        tuple[str, date], list[tuple[str, np.ndarray, str, int, int, float]]
    ],
    embedder: TextEmbedder,
    sim_threshold: float = 0.92,
) -> list[dict]:
    """Encode GT posts and match them to DB messages via (channel, date +- 1d) + cosine sim."""
    gt_embeddings = embedder.encode_texts(
        [p["text"] for p in gt_posts],
        prefix="passage",
    )

    matched: list[dict] = []
    used_msg_ids: set[str] = set()

    for post, gt_emb in zip(gt_posts, gt_embeddings):
        candidates = []
        for delta in (-1, 0, 1):
            key = (post["channel"], post["pub_date"] + timedelta(days=delta))
            candidates.extend(by_channel_date.get(key, []))

        if not candidates:
            continue

        cand_matrix = np.stack([c[1] for c in candidates])
        sims = cand_matrix @ gt_emb
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= sim_threshold:
            msg_id, db_emb, db_text, c_cnt, u_comm, avg_len = candidates[
                best_idx
            ]
            if msg_id in used_msg_ids:
                continue
            used_msg_ids.add(msg_id)
            matched.append(
                {
                    "message_id": msg_id,
                    "gt_cluster_id": post["gt_cluster_id"],
                    "channel": post["channel"],
                    "pub_date": post["pub_date"],
                    "text": db_text,
                    "embedding": db_emb,
                    "comments_count": c_cnt,
                    "unique_commenters": u_comm,
                    "avg_comment_len": avg_len,
                }
            )

    return matched


def run_pure_embedding_baseline(
    matched_posts: list[dict],
    similarity_threshold: float = 0.93,
    window_days: int = 1,
) -> list[int]:
    """Baseline clustering using only dense cosine similarity + temporal window."""
    ordered = sorted(
        matched_posts, key=lambda x: (x["pub_date"], x["message_id"])
    )
    active: list[dict] = []
    pred_map: dict[str, int] = {}
    next_id = 0

    for item in ordered:
        cutoff = item["pub_date"] - timedelta(days=window_days)
        active = [c for c in active if c["date"] >= cutoff]

        if not active:
            cid = next_id
            next_id += 1
            active.append(
                {
                    "id": cid,
                    "date": item["pub_date"],
                    "vecs": [item["embedding"]],
                    "centroid": item["embedding"].copy(),
                }
            )
            pred_map[item["message_id"]] = cid
            continue

        centroids = np.stack([c["centroid"] for c in active])
        sims = centroids @ item["embedding"]
        best_idx = int(np.argmax(sims))

        if float(sims[best_idx]) >= similarity_threshold:
            cand = active[best_idx]
            cand["vecs"].append(item["embedding"])
            mean_v = np.stack(cand["vecs"]).mean(axis=0)
            norm = np.linalg.norm(mean_v)
            if norm > 0:
                cand["centroid"] = mean_v / norm
            pred_map[item["message_id"]] = cand["id"]
        else:
            cid = next_id
            next_id += 1
            active.append(
                {
                    "id": cid,
                    "date": item["pub_date"],
                    "vecs": [item["embedding"]],
                    "centroid": item["embedding"].copy(),
                }
            )
            pred_map[item["message_id"]] = cid

    return [pred_map[p["message_id"]] for p in matched_posts]


def compute_pairwise_metrics(
    labels_true: list[str],
    labels_pred: list[int],
) -> tuple[float, float, float]:
    """Compute Pairwise Precision, Recall, and F1 over all post pairs."""
    tp = fp = fn = 0
    n = len(labels_true)
    for i in range(n):
        t_i = labels_true[i]
        p_i = labels_pred[i]
        for j in range(i + 1, n):
            same_true = t_i == labels_true[j]
            same_pred = p_i == labels_pred[j]
            if same_true and same_pred:
                tp += 1
            elif not same_true and same_pred:
                fp += 1
            elif same_true and not same_pred:
                fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return precision, recall, f1


def main() -> None:
    setup_logging()

    msg_repo = MessageRepository()
    event_repo = EventRepository()
    embedder = TextEmbedder(use_fp16=False)

    gt_posts, jinsa_ids = load_ground_truth_posts()
    logger.info(
        "Loaded %d ground-truth posts across overlapping dates.", len(gt_posts)
    )

    by_channel_date = msg_repo.fetch_date_range_lookup(
        min_date=date(2026, 6, 27),
        max_date=date(2026, 11, 1),
    )
    msg_to_event = event_repo.fetch_message_to_event_map()
    matched = match_gt_to_db(gt_posts, by_channel_date, embedder)

    gt_counts: dict[str, int] = defaultdict(int)
    for m in matched:
        gt_counts[m["gt_cluster_id"]] += 1
    eval_posts = [m for m in matched if gt_counts[m["gt_cluster_id"]] >= 2]

    labels_true = [p["gt_cluster_id"] for p in eval_posts]
    labels_baseline = run_pure_embedding_baseline(eval_posts)

    labels_hybrid: list[int] = []
    singleton_id = -1
    for p in eval_posts:
        ev = msg_to_event.get(p["message_id"])
        if ev is not None:
            labels_hybrid.append(ev[0])
        else:
            labels_hybrid.append(singleton_id)
            singleton_id -= 1

    base_p, base_r, base_f1 = compute_pairwise_metrics(
        labels_true, labels_baseline
    )
    base_ari = adjusted_rand_score(labels_true, labels_baseline)
    base_nmi = normalized_mutual_info_score(labels_true, labels_baseline)

    hyb_p, hyb_r, hyb_f1 = compute_pairwise_metrics(labels_true, labels_hybrid)
    hyb_ari = adjusted_rand_score(labels_true, labels_hybrid)
    hyb_nmi = normalized_mutual_info_score(labels_true, labels_hybrid)

    gt_groups: dict[str, list[dict]] = defaultdict(list)
    for p in eval_posts:
        gt_groups[p["gt_cluster_id"]].append(p)

    regular_scores: list[float] = []
    jinsa_scores: list[float] = []
    confirmed_gt_events = 0

    for cid, members in gt_groups.items():
        ev_infos = [
            msg_to_event[m["message_id"]]
            for m in members
            if m["message_id"] in msg_to_event
        ]
        if not ev_infos:
            best_score = 0.0
            is_conf = False
        else:
            best_ev = max(ev_infos, key=lambda x: x[1])
            best_score = best_ev[1]
            is_conf = best_ev[2]

        if is_conf:
            confirmed_gt_events += 1
        if cid in jinsa_ids:
            jinsa_scores.append(best_score)
        else:
            regular_scores.append(best_score)

    total_gt_events = len(gt_groups)
    conf_recall = (
        confirmed_gt_events / total_gt_events * 100 if total_gt_events else 0.0
    )

    print("\n=== BENCHMARK EVALUATION AGAINST GROUND-TRUTH CLUSTERS ===")
    print(f"Matched posts evaluated:   {len(eval_posts):,}")
    print(f"Ground-truth events:       {total_gt_events:,}")
    print(
        "\n--- Clustering Quality Comparison (Baseline vs Hybrid Method) ---"
    )
    print(
        f"{'Method':<32} | {'Prec':>6} | {'Recall':>6} | {'F1':>6} | {'ARI':>6} | {'NMI':>6}"
    )
    print("-" * 76)
    print(
        f"{'Baseline (Pure E5 >= 0.93)':<32} | "
        f"{base_p:6.3f} | {base_r:6.3f} | {base_f1:6.3f} | {base_ari:6.3f} | {base_nmi:6.3f}"
    )
    print(
        f"{'Hybrid (E5 + Entities + Locs)':<32} | "
        f"{hyb_p:6.3f} | {hyb_r:6.3f} | {hyb_f1:6.3f} | {hyb_ari:6.3f} | {hyb_nmi:6.3f}"
    )

    print(
        "\n--- Event Confirmation & Coordinated Seeding (Jinsa) Diagnostics ---"
    )
    print(
        f"Ground-truth events confirmed (is_verified=True): "
        f"{confirmed_gt_events}/{total_gt_events} ({conf_recall:.1f}%)"
    )
    if regular_scores:
        print(
            f"Mean verification score V(C) [Regular news, n={len(regular_scores)}]: "
            f"{np.mean(regular_scores):.4f}"
        )
    if jinsa_scores:
        print(
            f"Mean verification score V(C) [Jinsa/Coordinated, n={len(jinsa_scores)}]: "
            f"{np.mean(jinsa_scores):.4f}"
        )


if __name__ == "__main__":
    main()
