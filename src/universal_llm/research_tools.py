from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote, urljoin

from langchain_core.tools import StructuredTool

_ZXXK_SEARCH_BASE = "https://search.zxxk.com/doc/"
_USER_AGENT = "Mozilla/5.0 (compatible; UniversalLLMTeacherAgent/0.2; +https://example.local)"
_WHITESPACE_RE = re.compile(r"\s+")


def _require_httpx():
    try:
        import httpx
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guidance
        raise RuntimeError('缺少依赖 "httpx"，可执行以下命令安装: pip install -e ".[agent]"') from exc
    return httpx


def _require_bs4():
    try:
        from bs4 import BeautifulSoup
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency guidance
        raise RuntimeError('缺少依赖 "beautifulsoup4"，可执行以下命令安装: pip install -e ".[agent]"') from exc
    return BeautifulSoup


def _normalize_space(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _clean_field(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = _normalize_space(value).strip("- ")
    return normalized or None


def build_zxxk_search_url(query: str) -> str:
    query = query.strip()
    if not query:
        raise ValueError("query 不能为空")
    return f"{_ZXXK_SEARCH_BASE}?kw={quote(query)}"


def search_zxxk_resources(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search subject-related materials from 学科网.

    Args:
        query: Search keyword appended to `https://search.zxxk.com/doc/?kw=`.
        max_results: Number of materials to keep, recommended 3-10.
    """
    httpx = _require_httpx()
    BeautifulSoup = _require_bs4()

    query = query.strip()
    if not query:
        raise ValueError("query 不能为空")

    max_results = max(1, min(int(max_results), 10))
    search_url = build_zxxk_search_url(query)

    response = httpx.get(
        search_url,
        headers={"User-Agent": _USER_AGENT},
        timeout=20.0,
        follow_redirects=True,
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    total_count = 0
    count_node = soup.select_one("div.result div.count span")
    if count_node is not None:
        digits = re.sub(r"\D", "", count_node.get_text(" ", strip=True))
        if digits:
            total_count = int(digits)

    materials: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for panel in soup.select("div.material-pannel"):
        title_node = panel.select_one("a.title[href]")
        if title_node is None:
            continue

        resource_url = urljoin(search_url, title_node.get("href") or "")
        if not resource_url or resource_url in seen_urls:
            continue

        resource_name = _clean_field(title_node.get("title") or title_node.get_text(" ", strip=True))
        if not resource_name:
            continue

        album_node = panel.select_one("div.album a.name[href]")
        album_name = _clean_field(
            album_node.get("title") if album_node is not None else None
        ) or _clean_field(album_node.get_text(" ", strip=True) if album_node is not None else None)
        album_url = urljoin(search_url, album_node.get("href") or "") if album_node is not None else None
        if album_url and album_url.endswith("/undefined.html"):
            album_url = None
        if album_name == "undefined":
            album_name = None

        tags = [
            _normalize_space(span.get_text(" ", strip=True))
            for span in panel.select("div.attribute span")
            if _normalize_space(span.get_text(" ", strip=True))
        ]

        quality = _clean_field(panel.select_one(".boutique-tag").get_text(" ", strip=True) if panel.select_one(".boutique-tag") else None)
        pages = _clean_field(panel.select_one(".page").get_text(" ", strip=True) if panel.select_one(".page") else None)

        feature_items = [
            _normalize_space(item.get_text(" ", strip=True))
            for item in panel.select("div.feature span.item")
            if _normalize_space(item.get_text(" ", strip=True))
        ]
        publish_time = feature_items[0] if feature_items else None
        downloads = None
        for item in feature_items[1:]:
            if "下载量" in item:
                downloads = item
                break

        seen_urls.add(resource_url)
        materials.append(
            {
                "resource_name": resource_name,
                "title": resource_name,
                "resource_url": resource_url,
                "album_name": album_name,
                "album_url": album_url,
                "tags": tags,
                "quality": quality,
                "pages": pages,
                "publish_time": publish_time,
                "downloads": downloads,
            }
        )
        if len(materials) >= max_results:
            break

    return {
        "query": query,
        "search_url": search_url,
        "total_count": total_count,
        "results": materials,
    }


def build_teacher_tools(*, default_search_results: int = 5) -> list[StructuredTool]:
    def _search(query: str, max_results: int = default_search_results) -> dict[str, Any]:
        """在学科网中搜索学科资料，返回资料名称、专辑名称、标签和资料链接。"""
        return search_zxxk_resources(query=query, max_results=max_results)

    return [
        StructuredTool.from_function(
            _search,
            name="search_zxxk_resources",
            description=(
                "在学科网搜索资料。"
                "输入应该是查询关键词，例如“数学二模”“高中物理 牛顿第二定律”“高三化学 电解池”。"
            ),
        )
    ]
