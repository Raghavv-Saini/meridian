"""Strict as_of SQLite evidence loader and campaign brief reader."""

from __future__ import annotations

import csv
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from config import Config

_DB_FILES: dict[str, str] = {
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "ads": "ads.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ab_tests": "ab_tests.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

_CAMPAIGN_ID_BACKTICK_RE = re.compile(r"`(campaign_\d+)`")
_CAMPAIGN_ID_FALLBACK_RE = re.compile(r"\b(campaign_\d+)\b")


def _parse_optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return float(stripped)


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))


class EvidenceStore:
    """Read-only, thread-safe SQLite evidence loader enforcing strict as_of cutoffs."""

    def __init__(self, dataset_dir: Path | str | None = None) -> None:
        if dataset_dir is None:
            dataset_dir = Config.from_env().dataset_dir
        self.dataset_dir = Path(dataset_dir).resolve()
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._briefs: dict[str, tuple[str, str]] = self._index_campaign_briefs()

    @classmethod
    def from_config(cls, config: Config) -> "EvidenceStore":
        return cls(dataset_dir=config.dataset_dir)

    def __enter__(self) -> "EvidenceStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all open SQLite connections created by this store."""
        with self._conn_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._all_conns.clear()
        if hasattr(self._local, "conns"):
            self._local.conns.clear()

    def _get_conn(self, db_key: str) -> sqlite3.Connection:
        conns: dict[str, sqlite3.Connection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        conn = conns.get(db_key)
        if conn is None:
            db_path = self.dataset_dir / _DB_FILES[db_key]
            if not db_path.exists():
                raise FileNotFoundError(f"SQLite database not found: {db_path}")
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            conns[db_key] = conn
            with self._conn_lock:
                self._all_conns.append(conn)
        return conn

    def _query(self, db_key: str, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> list[dict[str, Any]]:
        conn = self._get_conn(db_key)
        cur = conn.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]

    def _index_campaign_briefs(self) -> dict[str, tuple[str, str]]:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        index: dict[str, tuple[str, str]] = {}
        if not briefs_dir.exists():
            return index
        for path in sorted(briefs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            match = _CAMPAIGN_ID_BACKTICK_RE.search(text) or _CAMPAIGN_ID_FALLBACK_RE.search(text)
            if match:
                campaign_id = match.group(1)
                rel_path = path.relative_to(self.dataset_dir).as_posix()
                index[campaign_id] = (text, rel_path)
        return index

    @staticmethod
    def load_requests(csv_path: Path | str) -> list[dict[str, Any]]:
        """Load marketing request rows from CSV with normalized types."""
        path = Path(csv_path)
        requests: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                requests.append(
                    {
                        "case_id": row["case_id"].strip(),
                        "campaign_id": row["campaign_id"].strip(),
                        "question": row["question"].strip(),
                        "as_of": row["as_of"].strip(),
                        "decision_deadline": row["decision_deadline"].strip(),
                        "budget_usd": float(row["budget_usd"].strip()),
                        "objective": row["objective"].strip(),
                        "success_event": row["success_event"].strip(),
                        "outcome_value_usd": _parse_optional_float(row.get("outcome_value_usd")),
                        "incentive_cost_usd": _parse_optional_float(row.get("incentive_cost_usd")),
                        "secondary_metric": row["secondary_metric"].strip(),
                        "secondary_operator": row["secondary_operator"].strip(),
                        "secondary_limit_pct": float(row["secondary_limit_pct"].strip()),
                    }
                )
        return requests

    def get_campaign_brief(self, campaign_id: str) -> tuple[str, str]:
        """Return (brief_text, relative_brief_path) for a campaign_id."""
        if campaign_id not in self._briefs:
            raise KeyError(f"No campaign brief found for campaign_id={campaign_id!r}")
        return self._briefs[campaign_id]

    def get_ad(self, ad_id: str) -> dict[str, Any] | None:
        """Fetch a single ad metadata row by ad_id."""
        rows = self._query("ads", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))
        return rows[0] if rows else None

    def get_campaign_ads(self, campaign_id: str, include_peers: bool = False) -> list[dict[str, Any]]:
        """Fetch all ads for a campaign_id (optionally including peer ads)."""
        if include_peers:
            return self._query(
                "ads",
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            )
        return self._query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
            (campaign_id,),
        )

    def _fetch_ads_map(self, ad_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ad_ids:
            return {}
        unique_ids = sorted(set(ad_ids))
        rows = self._query(
            "ads",
            f"SELECT * FROM ads WHERE ad_id IN ({_placeholders(len(unique_ids))})",
            unique_ids,
        )
        return {row["ad_id"]: row for row in rows}

    def _fetch_latest_outcomes(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        rows = self._query(
            "outcome_reports",
            (
                f"SELECT * FROM outcome_reports "
                f"WHERE delivery_id IN ({_placeholders(len(unique_ids))}) "
                f"AND reported_on <= ? "
                f"ORDER BY delivery_id, event, reported_on ASC, report_id ASC"
            ),
            [*unique_ids, as_of],
        )
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            latest[(row["delivery_id"], row["event"])] = row
        return latest

    def _fetch_latest_secondary(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[tuple[str, str], dict[str, Any]]:
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        rows = self._query(
            "secondary_reports",
            (
                f"SELECT * FROM secondary_reports "
                f"WHERE delivery_id IN ({_placeholders(len(unique_ids))}) "
                f"AND reported_on <= ? "
                f"ORDER BY delivery_id, metric, reported_on ASC, report_id ASC"
            ),
            [*unique_ids, as_of],
        )
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            latest[(row["delivery_id"], row["metric"])] = row
        return latest

    def _fetch_active_ad_limits(
        self, scope_ids: list[str], as_of: str
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
        if not scope_ids:
            return {}, []
        unique_ids = sorted(set(scope_ids))
        rows = self._query(
            "ad_limits",
            (
                f"SELECT * FROM ad_limits "
                f"WHERE scope_id IN ({_placeholders(len(unique_ids))}) "
                f"AND reported_on <= ? "
                f"AND effective_on <= ? "
                f"ORDER BY scope_id, ad_id, effective_on ASC, reported_on ASC, limit_id ASC"
            ),
            [*unique_ids, as_of, as_of],
        )
        active: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            active[(row["scope_id"], row["ad_id"])] = row

        visible_notes = [
            {
                "limit_id": row["limit_id"],
                "scope_id": row["scope_id"],
                "ad_id": row["ad_id"],
                "max_spend_usd": row["max_spend_usd"],
                "remaining_capacity": row["remaining_capacity"],
                "effective_on": row["effective_on"],
                "reported_on": row["reported_on"],
                "reason": row["reason"],
            }
            for _, row in sorted(active.items())
        ]
        return active, visible_notes

    def _fetch_ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        rows = self._query(
            "ab_tests",
            (
                f"SELECT * FROM ab_tests "
                f"WHERE delivery_id IN ({_placeholders(len(unique_ids))}) "
                f"AND reported_on <= ? "
                f"ORDER BY comparison_id, arm_id, delivery_id"
            ),
            [*unique_ids, as_of],
        )
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for row in rows:
            grouped.setdefault(row["comparison_id"], {}).setdefault(row["arm_id"], []).append(row)

        comparisons: list[dict[str, Any]] = []
        for comparison_id in sorted(grouped.keys()):
            arms_map = grouped[comparison_id]
            arms: list[dict[str, Any]] = []
            comp_reported_on = ""
            for arm_id in sorted(arms_map.keys()):
                arm_rows = arms_map[arm_id]
                arm_reported_on = max(r["reported_on"] for r in arm_rows)
                if arm_reported_on > comp_reported_on:
                    comp_reported_on = arm_reported_on
                arms.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": [r["delivery_id"] for r in arm_rows],
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "reported_on": arm_reported_on,
                        "rows": arm_rows,
                    }
                )
            comparisons.append(
                {
                    "comparison_id": comparison_id,
                    "reported_on": comp_reported_on,
                    "arms": arms,
                }
            )
        return comparisons

    def _fetch_video_segments(
        self, delivery_ids: list[str], as_of: str
    ) -> dict[str, list[dict[str, Any]]]:
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        rows = self._query(
            "video_segment_metrics",
            (
                f"SELECT * FROM video_segment_metrics "
                f"WHERE delivery_id IN ({_placeholders(len(unique_ids))}) "
                f"AND reported_on <= ? "
                f"ORDER BY delivery_id, segment_start_ms ASC, segment_end_ms ASC, segment_report_id ASC"
            ),
            [*unique_ids, as_of],
        )
        by_delivery: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_delivery.setdefault(row["delivery_id"], []).append(row)
        return by_delivery

    def _fetch_peer_ads(self, campaign_id: str, as_of: str) -> list[dict[str, Any]]:
        peer_rows = self._query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
            (campaign_id,),
        )
        if not peer_rows:
            return []

        peer_ad_ids = [row["ad_id"] for row in peer_rows]
        peer_deliveries = self._query(
            "delivery_report",
            (
                f"SELECT * FROM delivery_report "
                f"WHERE ad_id IN ({_placeholders(len(peer_ad_ids))}) "
                f"AND delivery_date <= ? "
                f"ORDER BY delivery_date, delivery_id"
            ),
            [*peer_ad_ids, as_of],
        )

        peer_scope_ids = sorted({d["scope_id"] for d in peer_deliveries})
        peer_scopes: dict[str, dict[str, Any]] = {}
        if peer_scope_ids:
            scope_rows = self._query(
                "case_scopes",
                f"SELECT * FROM case_scopes WHERE scope_id IN ({_placeholders(len(peer_scope_ids))})",
                peer_scope_ids,
            )
            peer_scopes = {s["scope_id"]: s for s in scope_rows}

        peer_delivery_ids = [d["delivery_id"] for d in peer_deliveries]
        peer_outcomes = self._fetch_latest_outcomes(peer_delivery_ids, as_of)
        peer_secondary = self._fetch_latest_secondary(peer_delivery_ids, as_of)
        peer_video_segments = self._fetch_video_segments(peer_delivery_ids, as_of)

        outcomes_by_delivery: dict[str, dict[str, dict[str, Any]]] = {}
        for (did, event), row in peer_outcomes.items():
            outcomes_by_delivery.setdefault(did, {})[event] = row

        secondary_by_delivery: dict[str, dict[str, dict[str, Any]]] = {}
        for (did, metric), row in peer_secondary.items():
            secondary_by_delivery.setdefault(did, {})[metric] = row

        deliveries_by_ad: dict[str, list[dict[str, Any]]] = {}
        for d in peer_deliveries:
            did = d["delivery_id"]
            enriched = {
                **d,
                "scope": peer_scopes.get(d["scope_id"]),
                "outcomes_latest": outcomes_by_delivery.get(did, {}),
                "secondary_latest": secondary_by_delivery.get(did, {}),
                "video_segments": peer_video_segments.get(did, []),
            }
            deliveries_by_ad.setdefault(d["ad_id"], []).append(enriched)

        return [
            {
                **peer,
                "deliveries": deliveries_by_ad.get(peer["ad_id"], []),
            }
            for peer in peer_rows
        ]

    def get_case_raw_evidence(self, request: dict[str, Any]) -> dict[str, Any]:
        """Assemble all visible evidence for a request strictly enforcing as_of cutoffs."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]

        brief_text, brief_path = self.get_campaign_brief(campaign_id)

        scopes = self._query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )
        scope_ids = [s["scope_id"] for s in scopes]

        deliveries: list[dict[str, Any]] = []
        if scope_ids:
            raw_deliveries = self._query(
                "delivery_report",
                (
                    f"SELECT * FROM delivery_report "
                    f"WHERE scope_id IN ({_placeholders(len(scope_ids))}) "
                    f"AND delivery_date <= ? "
                    f"ORDER BY delivery_date, delivery_id"
                ),
                [*scope_ids, as_of],
            )
            ads_map = self._fetch_ads_map([d["ad_id"] for d in raw_deliveries])
            for d in raw_deliveries:
                ad_meta = ads_map.get(d["ad_id"], {})
                deliveries.append(
                    {
                        **d,
                        "campaign_id": ad_meta.get("campaign_id"),
                        "ad_copy": ad_meta.get("ad_copy"),
                        "cta": ad_meta.get("cta"),
                        "media_path": ad_meta.get("media_path", ""),
                        "ad_source": ad_meta.get("ad_source"),
                        "brand": ad_meta.get("brand"),
                    }
                )

        delivery_ids = [d["delivery_id"] for d in deliveries]
        outcomes_latest = self._fetch_latest_outcomes(delivery_ids, as_of)
        secondary_latest = self._fetch_latest_secondary(delivery_ids, as_of)
        active_ad_limits, visible_limit_notes = self._fetch_active_ad_limits(scope_ids, as_of)
        ab_tests = self._fetch_ab_tests(delivery_ids, as_of)
        video_segments = self._fetch_video_segments(delivery_ids, as_of)
        peer_ads = self._fetch_peer_ads(campaign_id, as_of)

        return {
            "brief_text": brief_text,
            "brief_path": brief_path,
            "scopes": scopes,
            "deliveries": deliveries,
            "outcomes_latest": outcomes_latest,
            "secondary_latest": secondary_latest,
            "active_ad_limits": active_ad_limits,
            "visible_limit_notes": visible_limit_notes,
            "ab_tests": ab_tests,
            "video_segments": video_segments,
            "peer_ads": peer_ads,
        }

    @staticmethod
    def collect_visible_source_ids(
        request: dict[str, Any], raw_evidence: dict[str, Any]
    ) -> set[str]:
        """Collect every valid, cutoff-visible source_id for citation verification."""
        ids: set[str] = {request["case_id"]}
        for scope in raw_evidence.get("scopes", []):
            ids.add(scope["scope_id"])
        for delivery in raw_evidence.get("deliveries", []):
            ids.add(delivery["delivery_id"])
            ids.add(delivery["ad_id"])
        for row in raw_evidence.get("outcomes_latest", {}).values():
            ids.add(row["report_id"])
        for row in raw_evidence.get("secondary_latest", {}).values():
            ids.add(row["report_id"])
        for row in raw_evidence.get("active_ad_limits", {}).values():
            ids.add(row["limit_id"])
        for comp in raw_evidence.get("ab_tests", []):
            ids.add(comp["comparison_id"])
        for seg_list in raw_evidence.get("video_segments", {}).values():
            for seg in seg_list:
                ids.add(seg["segment_report_id"])
        for peer in raw_evidence.get("peer_ads", []):
            ids.add(peer["ad_id"])
            for pdel in peer.get("deliveries", []):
                ids.add(pdel["delivery_id"])
                if pdel.get("scope"):
                    ids.add(pdel["scope"]["scope_id"])
                for row in pdel.get("outcomes_latest", {}).values():
                    ids.add(row["report_id"])
                for row in pdel.get("secondary_latest", {}).values():
                    ids.add(row["report_id"])
                for seg in pdel.get("video_segments", []):
                    ids.add(seg["segment_report_id"])
        return ids
