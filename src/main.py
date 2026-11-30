import argparse
from datetime import date, timedelta

from src.models.domain import ExtractedFeatures
from src.nlp.embedder import TextEmbedder
from src.nlp.feature_extractor import FeatureExtractor
from src.preprocessing.text_cleaner import clean_text
from src.settings.settings import settings
from src.storage.repositories import EventRepository
from src.verification.clusterer import EventClusterer


class EventCLI:
    """Interactive CLI controller for browsing, searching, and simulating events."""

    def __init__(self) -> None:
        self.repo = EventRepository()
        self.embedder = TextEmbedder(use_fp16=False)
        self.extractor = FeatureExtractor()
        self.clusterer = EventClusterer(
            extractor=self.extractor,
            window_days=settings.event_window_days,
        )

    def list_events(self, args: argparse.Namespace) -> None:
        rows = self.repo.list_events(
            status=args.status,
            event_date=args.date,
            location=args.location,
            min_posts=args.min_posts,
            limit=args.limit,
        )
        if not rows:
            print("No events found matching the specified filters.")
            return

        print(
            f"\n{'ID':>6} | {'Date':<10} | {'Status':<14} | {'V(C)':>6} | "
            f"{'Posts/Src':<9} | {'Locations':<18} | Description"
        )
        print("-" * 120)
        for eid, edate, status, v_score, p_cnt, u_cnt, locs, desc in rows:
            loc_str = ", ".join(locs[:2]) if locs else "—"
            short_desc = desc.replace("\n", " ")[:55]
            print(
                f"{eid:>6} | {str(edate):<10} | {status:<14} | {v_score:6.3f} | "
                f"{f'{p_cnt}/{u_cnt}':<9} | {loc_str:<18} | {short_desc}..."
            )

    def show_event(self, args: argparse.Namespace) -> None:
        event, members = self.repo.get_event_with_members(args.event_id)
        if not event:
            print(f"Event #{args.event_id} not found.")
            return

        (
            eid,
            desc,
            edate,
            first_d,
            last_d,
            origin,
            locs,
            ents,
            p_cnt,
            u_cnt,
            coh,
            v_score,
            status,
            is_ver,
        ) = event

        verdict = "CONFIRMED" if is_ver else f"UNCONFIRMED ({status})"
        print("\n" + "=" * 84)
        print(f"Information Event #{eid} | {verdict}")
        print("=" * 84)
        print(f"Description:         {desc}")
        print(
            f"Confirmation Score:  V(C) = {v_score:.4f} (coherence = {coh:.4f})"
        )
        print(f"Related Messages:    {p_cnt} | Independent Sources: {u_cnt}")
        print(
            f"Propagation Window:  {first_d} .. {last_d} (anchor date: {edate})"
        )
        print(f"Origin Source:       {origin}")
        print(f"Locations:           {', '.join(locs) if locs else '—'}")
        print(f"Entities:            {', '.join(ents) if ents else '—'}")
        print("-" * 84)
        print("Chronological Message Chain:")

        for idx, m in enumerate(members, start=1):
            mid, ch, mdate, c_cnt, u_comm, sim, is_orig, mtext = m
            role = "ORIGIN" if is_orig else f"CONFIRMATION (sim={sim:.3f})"
            print(f"\n  {idx}. [{mdate}] {ch} — {role}")
            print(
                f"     Comments: {c_cnt} (unique users: {u_comm}) | ID: {mid}"
            )
            print(f"     Text: {mtext}")
        print("=" * 84)

    def search_events(self, args: argparse.Namespace) -> None:
        cleaned = clean_text(args.query)
        query_vec = self.embedder.encode_one(cleaned, prefix="query")
        rows = self.repo.search_by_embedding(query_vec, limit=args.limit)

        print(f"\nSemantic search results for query: «{cleaned}»\n")
        print(
            f"{'ID':>6} | {'Date':<10} | {'CosSim':>6} | {'V(C)':>6} | {'Src':>4} | Description"
        )
        print("-" * 105)
        for eid, edate, _, v_score, u_cnt, sim, desc in rows:
            print(
                f"{eid:>6} | {str(edate):<10} | {sim:6.3f} | {v_score:6.3f} | "
                f"{u_cnt:>4} | {desc.replace(chr(10), ' ')[:55]}..."
            )

    def simulate_message(self, args: argparse.Namespace) -> None:
        cleaned = clean_text(args.text)
        msg_date = date.fromisoformat(args.date)
        vec = self.embedder.encode_one(cleaned, prefix="passage")
        features = self.extractor.extract(cleaned)
        tokens = self.extractor.extract_tokens(cleaned)

        min_d = msg_date - timedelta(days=settings.event_window_days)
        max_d = msg_date + timedelta(days=settings.event_window_days)
        candidates = self.repo.find_candidates_in_window(
            vec, min_d, max_d, limit=10
        )

        print("\n=== REAL-TIME INCOMING MESSAGE SIMULATION ===")
        print(f"Source:     {args.source} | Date: {msg_date}")
        print(f"Text:       {cleaned}")
        print(
            f"Locations:  {', '.join(l.removeprefix('loc:') for l in features.locations) or '—'}"
        )
        print(
            f"Entities:   {', '.join(e.removeprefix('ent:') for e in features.entities) or '—'}"
        )

        best_match = None
        best_hybrid = -1.0

        for (
            eid,
            edate,
            desc,
            locs,
            ents,
            u_cnt,
            v_score,
            emb_sim,
        ) in candidates:
            if emb_sim < self.clusterer.embedding_candidate_threshold:
                continue

            cand_features = ExtractedFeatures(
                locations=frozenset(f"loc:{l}" for l in locs),
                entities=frozenset(f"ent:{e}" for e in ents),
                objects=frozenset(),
                numbers=frozenset(),
            )
            ent_sim, loc_conflict = self.extractor.compute_entity_similarity(
                cand_features, features
            )
            lex_sim = self.extractor.token_jaccard(
                self.extractor.extract_tokens(desc), tokens
            )
            penalty = (
                self.clusterer.location_conflict_penalty
                if loc_conflict
                else 0.0
            )
            hybrid = (
                0.75 * float(emb_sim)
                + 0.15 * ent_sim
                + 0.10 * lex_sim
                - penalty
            )

            if (
                hybrid >= self.clusterer.hybrid_match_threshold
                and hybrid > best_hybrid
            ):
                best_hybrid = hybrid
                best_match = (
                    eid,
                    edate,
                    desc,
                    u_cnt,
                    v_score,
                    float(emb_sim),
                    hybrid,
                )

        print("-" * 72)
        if best_match:
            eid, edate, desc, u_cnt, v_score, emb_sim, hybrid = best_match
            print(
                f"DECISION: Message assigned to existing event #{eid} [{edate}]"
            )
            print(
                f"  Embedding similarity: {emb_sim:.4f} | Hybrid score: {hybrid:.4f}"
            )
            print(
                f"  Current event status: sources={u_cnt}, V(C)={v_score:.3f}"
            )
            print(f"  Event description: {desc[:180]}...")
            print("  -> Source registered as additional event confirmation.")
        else:
            print(
                "DECISION: No matching events found within the sliding time window."
            )
            print(
                "  -> Created a NEW candidate event (status: single_source, awaiting confirmation)."
            )


def build_parser(cli: EventCLI) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="event-verifier",
        description="CLI prototype for detecting and confirming information events in text streams",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_list = subparsers.add_parser(
        "list", help="List detected events with optional filters"
    )
    p_list.add_argument(
        "--status",
        choices=["all", "confirmed", "low_confidence", "single_source"],
        default="confirmed",
        help="Filter by confirmation status",
    )
    p_list.add_argument(
        "--date", type=str, help="Filter by event date (YYYY-MM-DD)"
    )
    p_list.add_argument(
        "--location",
        type=str,
        help="Filter by normalized location (e.g. київ)",
    )
    p_list.add_argument(
        "--min-posts", type=int, default=2, help="Minimum posts per event"
    )
    p_list.add_argument(
        "--limit",
        type=int,
        default=15,
        help="Maximum number of rows to display",
    )
    p_list.set_defaults(func=cli.list_events)

    p_show = subparsers.add_parser(
        "show", help="Show detailed Event Card and message chain by ID"
    )
    p_show.add_argument("event_id", type=int, help="Event ID in the database")
    p_show.set_defaults(func=cli.show_event)

    p_search = subparsers.add_parser(
        "search", help="Semantic vector search over events"
    )
    p_search.add_argument("query", type=str, help="Search query text")
    p_search.add_argument(
        "--limit", type=int, default=10, help="Number of top results"
    )
    p_search.set_defaults(func=cli.search_events)

    p_sim = subparsers.add_parser(
        "simulate",
        help="Simulate real-time ingestion of a new incoming message",
    )
    p_sim.add_argument("text", type=str, help="Incoming message text")
    p_sim.add_argument(
        "--source",
        type=str,
        default="External Source",
        help="Source identifier",
    )
    p_sim.add_argument(
        "--date",
        type=str,
        default="2026-09-04",
        help="Publication date (YYYY-MM-DD)",
    )
    p_sim.set_defaults(func=cli.simulate_message)

    return parser


def main() -> None:
    cli = EventCLI()
    parser = build_parser(cli)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
