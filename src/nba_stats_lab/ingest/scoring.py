from typing import Dict, Optional, Tuple

TARGET_STATS: Dict[str, dict] = {
    "minutes": {"kind": "continuous", "distribution": "normal", "shrink_k": 10.0},
    "pts": {"kind": "continuous", "distribution": "normal", "shrink_k": 15.0},
    "reb": {"kind": "count", "distribution": "negbin", "shrink_k": 15.0},
    "ast": {"kind": "count", "distribution": "negbin", "shrink_k": 15.0},
    "fg3m": {"kind": "low_count", "distribution": "negbin", "shrink_k": 20.0},
    "stl": {"kind": "low_count", "distribution": "negbin", "shrink_k": 25.0},
    "blk": {"kind": "low_count", "distribution": "negbin", "shrink_k": 25.0},
    "tov": {"kind": "low_count", "distribution": "negbin", "shrink_k": 20.0},
    "pra": {"kind": "combo", "distribution": "normal", "shrink_k": 15.0},
    "pr": {"kind": "combo", "distribution": "normal", "shrink_k": 15.0},
    "pa": {"kind": "combo", "distribution": "normal", "shrink_k": 15.0},
    "ra": {"kind": "combo", "distribution": "normal", "shrink_k": 15.0},
    "dk_pts": {"kind": "dfs", "distribution": "normal", "shrink_k": 15.0},
}

MODEL_TARGET_STATS = [k for k in TARGET_STATS if k != "minutes"]

POSITION_GROUP_MAP: Dict[str, str] = {
    "PG": "G",
    "SG": "G",
    "G": "G",
    "G-F": "G",
    "SF": "F",
    "PF": "F",
    "F": "F",
    "F-G": "F",
    "F-C": "F",
    "C": "C",
    "C-F": "C",
}

# Known high-altitude / notable arena elevations (ft) keyed by lowercase city or venue substring
ALTITUDE_LOOKUP = {
    "denver": 5280.0,
    "salt lake": 4226.0,
    "utah": 4226.0,
    "phoenix": 1086.0,
    "mexico city": 7349.0,
}


def normalize_position_group(raw_position: Optional[str]) -> Optional[str]:
    """Maps ESPN NBA position strings to 3 stable groups: 'G', 'F', or 'C'."""
    if not raw_position:
        return None
    pos = str(raw_position).strip().upper()
    if pos in POSITION_GROUP_MAP:
        return POSITION_GROUP_MAP[pos]
    if "C" in pos and "G" not in pos:
        return "C"
    if "G" in pos:
        return "G"
    if "F" in pos:
        return "F"
    return None


def estimate_altitude_ft(city: Optional[str], venue_name: Optional[str] = None) -> float:
    """Returns approximate arena elevation in feet."""
    haystack = f"{city or ''} {venue_name or ''}".lower()
    for key, elev in ALTITUDE_LOOKUP.items():
        if key in haystack:
            return elev
    return 500.0


def parse_made_attempted(raw: Optional[str]) -> Tuple[int, int]:
    """Parses hyphenated ESPN shooting strings like '7-15' into (made, attempted)."""
    if raw is None:
        return 0, 0
    s = str(raw).strip()
    if not s or s in ("--", "-", "N/A"):
        return 0, 0
    parts = s.split("-")
    if len(parts) != 2:
        return 0, 0
    try:
        return int(float(parts[0])), int(float(parts[1]))
    except ValueError:
        return 0, 0


def parse_minutes(raw: Optional[str]) -> float:
    """Parses minutes strings like '34', '34:12', or '--' into decimal minutes."""
    if raw is None:
        return 0.0
    s = str(raw).strip()
    if not s or s in ("--", "-", "N/A"):
        return 0.0
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except (ValueError, IndexError):
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def safe_int(raw: Optional[str]) -> int:
    if raw is None:
        return 0
    s = str(raw).strip().replace("+", "")
    if not s or s in ("--", "-", "N/A"):
        return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


def compute_combos(pts: int, reb: int, ast: int) -> Tuple[int, int, int, int]:
    """Returns (pra, pr, pa, ra)."""
    return pts + reb + ast, pts + reb, pts + ast, reb + ast


def compute_dk_pts(
    pts: int,
    fg3m: int,
    reb: int,
    ast: int,
    stl: int,
    blk: int,
    tov: int,
) -> float:
    """
    DraftKings NBA Classic scoring:
      PTS*1 + 3PM*0.5 + REB*1.25 + AST*1.5 + STL*2 + BLK*2 - TOV*0.5
      + 1.5 for Double-Double (2+ categories >= 10 among PTS/REB/AST/STL/BLK)
      + 3.0 for Triple-Double (3+ categories >= 10 among PTS/REB/AST/STL/BLK)
    """
    score = (
        pts * 1.0
        + fg3m * 0.5
        + reb * 1.25
        + ast * 1.5
        + stl * 2.0
        + blk * 2.0
        - tov * 0.5
    )
    cats_10 = sum(1 for v in (pts, reb, ast, stl, blk) if v >= 10)
    if cats_10 >= 2:
        score += 1.5
    if cats_10 >= 3:
        score += 3.0
    return round(score, 2)


def compute_possessions(fga: int, fta: int, oreb: int, tov: int) -> float:
    """Standard Dean Oliver possession estimate."""
    return max(0.0, float(fga) + 0.44 * float(fta) - float(oreb) + float(tov))
