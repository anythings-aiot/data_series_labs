import csv
import http.cookiejar
import json
import re
import tempfile
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPCookieProcessor, Request, build_opener


API_URL = "https://tjj.gz.gov.cn/yx-report/ureport/preview/loadData"
PREVIEW_URL = "https://tjj.gz.gov.cn/yx-report/ureport/preview"
REPORT_FILE = "file:JDBB11.ureport.xml"
TOKEN = "84fa2db7992644b5a230bfa5534edb75"
BOOTSTRAP_SUM_DATE = "202609"
REQUEST_INTERVAL_SECONDS = 2
REVERSE_CSV_ORDER = True
REQUEST_HEADERS = {
    "Accept": "*/*",
    "Accept-Language": "zh-CN,zh;q=0.9,en-US;q=0.8,en;q=0.7",
    "Connection": "keep-alive",
    "Origin": "https://tjj.gz.gov.cn",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/158.0.0.0 Safari/537.36"
    ),
    "X-Requested-With": "XMLHttpRequest",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
}
OUTPUT_FILE = Path(__file__).with_name("guangzhou_energy.csv")
CSV_FIELDS = (
    "sum_date",
    "indicator",
    "unit",
    "current_month",
    "cumulative",
    "yoy_current_month_percent",
    "yoy_cumulative_percent",
)


class _MonthParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.months = []
        self._in_month_select = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "select" and attributes.get("name") == "sum_date":
            self._in_month_select = True
        elif tag == "option" and self._in_month_select:
            month = attributes.get("value", "")
            if re.fullmatch(r"\d{6}", month):
                self.months.append(month)

    def handle_endtag(self, tag):
        if tag == "select" and self._in_month_select:
            self._in_month_select = False


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self._in_row = False
        self._in_cell = False
        self._row = []
        self._cell = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._in_row = True
            self._row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cell = []

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell:
            self._row.append(" ".join("".join(self._cell).split()))
            self._in_cell = False
        elif tag == "tr" and self._in_row:
            self.rows.append(self._row)
            self._in_row = False


class _RateLimitedClient:
    def __init__(self):
        self._last_request_at = None
        self._opener = build_opener(
            HTTPCookieProcessor(http.cookiejar.CookieJar())
        )

    def _open(self, request):
        if self._last_request_at is not None:
            wait = REQUEST_INTERVAL_SECONDS - (
                time.monotonic() - self._last_request_at
            )
            if wait > 0:
                time.sleep(wait)

        self._last_request_at = time.monotonic()
        return self._opener.open(request, timeout=30)

    @staticmethod
    def _query(sum_date):
        return urlencode(
            {"_u": REPORT_FILE, "token": TOKEN, "sum_date": sum_date}
        )

    def initialize_session(self, sum_date):
        request = Request(
            f"{PREVIEW_URL}?{self._query(sum_date)}",
            headers={
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "User-Agent": REQUEST_HEADERS["User-Agent"],
            },
        )
        try:
            with self._open(request) as response:
                response.read()
        except (HTTPError, URLError, TimeoutError) as error:
            raise RuntimeError(f"初始化报表会话失败: {error}") from error

    def fetch(self, sum_date):
        request = Request(
            f"{API_URL}?{self._query(sum_date)}",
            data=b"",
            headers={
                **REQUEST_HEADERS,
                "Referer": f"{PREVIEW_URL}?{self._query(sum_date)}",
            },
            method="POST",
        )
        try:
            with self._open(request) as response:
                payload = json.load(response)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"请求月份 {sum_date} 失败: {error}") from error

        if not isinstance(payload, dict):
            raise RuntimeError(f"月份 {sum_date} 的接口响应不是 JSON 对象")
        return payload


def _available_months(payload):
    form = payload.get("searchFormData")
    form_html = form.get("html") if isinstance(form, dict) else None
    if not isinstance(form_html, str):
        raise ValueError("接口响应缺少 searchFormData.html，无法读取可用月份")

    parser = _MonthParser()
    parser.feed(form_html)
    if not parser.months:
        raise ValueError("接口响应中没有可用月份")
    return list(dict.fromkeys(parser.months))


def _month_row(payload, sum_date):
    table_html = payload.get("content")
    if not isinstance(table_html, str):
        raise ValueError(f"月份 {sum_date} 的接口响应缺少表格内容")

    parser = _TableParser()
    parser.feed(table_html)
    for row in parser.rows:
        if len(row) >= 7 and row[1] == "全社会用电量":
            return {
                "sum_date": sum_date,
                "indicator": row[1],
                "unit": row[2],
                "current_month": row[3],
                "cumulative": row[4],
                "yoy_current_month_percent": row[5],
                "yoy_cumulative_percent": row[6],
            }
    raise ValueError(f"月份 {sum_date} 的表格中未找到“全社会用电量”")


def _existing_months():
    if not OUTPUT_FILE.exists():
        return set()

    with OUTPUT_FILE.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or "sum_date" not in reader.fieldnames:
            raise ValueError(f"{OUTPUT_FILE} 缺少 sum_date 列，无法安全跳过已存在月份")
        return {
            row["sum_date"]
            for row in reader
            if row.get("sum_date")
        }


def _append_row(row):
    needs_header = not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0
    encoding = "utf-8-sig" if needs_header else "utf-8"
    with OUTPUT_FILE.open("a", encoding=encoding, newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)


def _sort_csv_months():
    if not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0:
        return

    with OUTPUT_FILE.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or "sum_date" not in reader.fieldnames:
            raise ValueError(f"{OUTPUT_FILE} 缺少 sum_date 列，无法排序")
        fieldnames = reader.fieldnames
        rows = list(reader)

    rows.sort(
        key=lambda row: row["sum_date"],
        reverse=not REVERSE_CSV_ORDER,
    )
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=OUTPUT_FILE.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(temp_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temp_path.replace(OUTPUT_FILE)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def main():
    client = _RateLimitedClient()
    client.initialize_session(BOOTSTRAP_SUM_DATE)
    bootstrap_payload = client.fetch(BOOTSTRAP_SUM_DATE)
    months = _available_months(bootstrap_payload)
    if BOOTSTRAP_SUM_DATE not in months:
        raise ValueError(
            f"探测月份 {BOOTSTRAP_SUM_DATE} 不在接口返回的可用月份中；"
            "请更新 BOOTSTRAP_SUM_DATE"
        )

    existing_months = _existing_months()
    print(f"发现 {len(months)} 个可用月份；CSV 已有 {len(existing_months)} 个月份")
    for sum_date in months:
        if sum_date in existing_months:
            print(f"跳过 {sum_date}（已存在）")
            continue

        payload = (
            bootstrap_payload
            if sum_date == BOOTSTRAP_SUM_DATE
            else client.fetch(sum_date)
        )
        row = _month_row(payload, sum_date)
        _append_row(row)
        existing_months.add(sum_date)
        print(f"已保存 {sum_date}")

    _sort_csv_months()


if __name__ == "__main__":
    main()
