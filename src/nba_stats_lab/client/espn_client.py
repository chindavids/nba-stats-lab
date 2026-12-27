import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple
import httpx
from tenacity import retry, stop_after_attempt, wait_fixed

from nba_stats_lab.config import (
    ESPN_CONCURRENCY,
    ESPN_REQUEST_DELAY_SEC,
    LEAGUE,
    SPORT,
)


class ESPNAPIError(Exception):
    """Custom exception for ESPN API failures."""


class ESPNClient:
    def __init__(
        self,
        request_delay_sec: float = ESPN_REQUEST_DELAY_SEC,
        concurrency: int = ESPN_CONCURRENCY,
    ):
        self.site_v2_url = (
            f"https://site.api.espn.com/apis/site/v2/sports/{SPORT}/{LEAGUE}"
        )
        self.web_v3_url = (
            f"https://site.web.api.espn.com/apis/common/v3/sports/{SPORT}/{LEAGUE}"
        )
        self.request_delay_sec = request_delay_sec
        self.concurrency = max(1, concurrency)
        self.http_client = httpx.Client(timeout=15.0)

    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def _get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Base GET method with retries and polite rate limiting."""
        if self.request_delay_sec > 0:
            time.sleep(self.request_delay_sec)
        response = self.http_client.get(url, params=params)
        if response.status_code != 200:
            raise ESPNAPIError(
                f"API Error {response.status_code} for {url}: {response.text[:300]}"
            )
        return response.json()

    def get_teams(self) -> Dict[str, Any]:
        return self._get(f"{self.site_v2_url}/teams")

    def get_team_roster(self, team_id: int) -> Dict[str, Any]:
        return self._get(f"{self.site_v2_url}/teams/{team_id}/roster")

    def get_scoreboard(self, date_str: str) -> Dict[str, Any]:
        return self._get(f"{self.site_v2_url}/scoreboard", params={"dates": date_str})

    def get_game_summary(self, game_id: int) -> Dict[str, Any]:
        return self._get(f"{self.site_v2_url}/summary", params={"event": game_id})

    def get_injuries(self) -> Dict[str, Any]:
        return self._get(f"{self.site_v2_url}/injuries")

    async def _async_get(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        url: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        async with sem:
            if self.request_delay_sec > 0:
                await asyncio.sleep(self.request_delay_sec)
            last_err: Optional[Exception] = None
            for attempt in range(3):
                try:
                    resp = await client.get(url, params=params)
                    if resp.status_code != 200:
                        raise ESPNAPIError(
                            f"API Error {resp.status_code} for {url}: {resp.text[:300]}"
                        )
                    return resp.json()
                except Exception as exc:
                    last_err = exc
                    if attempt < 2:
                        await asyncio.sleep(2.0)
            assert last_err is not None
            raise last_err

    async def fetch_game_summaries_async(
        self, game_ids: List[int]
    ) -> List[Tuple[int, Optional[Dict[str, Any]], Optional[Exception]]]:
        """Bounded concurrent fetch of ESPN game summaries."""
        sem = asyncio.Semaphore(self.concurrency)
        url = f"{self.site_v2_url}/summary"
        async with httpx.AsyncClient(timeout=20.0) as client:
            async def _fetch_one(gid: int):
                try:
                    data = await self._async_get(client, sem, url, params={"event": gid})
                    return gid, data, None
                except Exception as exc:
                    return gid, None, exc

            return await asyncio.gather(*(_fetch_one(gid) for gid in game_ids))

    def close(self):
        self.http_client.close()
