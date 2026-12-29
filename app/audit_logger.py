import logging
import os
import uuid
from logging.handlers import RotatingFileHandler
import streamlit as st

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "access_audit.log")


def _get_logger() -> logging.Logger:
    """建立執行緒安全的 Logger，檔案超過 5MB 自動輪替，最多保留 5 份。"""
    logger = logging.getLogger("streamlit_audit_logger")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = RotatingFileHandler(
            LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        formatter = logging.Formatter(
            "[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def get_visitor_info() -> dict:
    """取得訪客真實 IP（經 Cloudflare）、國家、裝置資訊與獨立 Session ID。"""
    if "_audit_session_id" not in st.session_state:
        st.session_state["_audit_session_id"] = uuid.uuid4().hex[:8]

    ip = "local"
    country = "unknown"
    user_agent = "unknown"

    try:
        headers = st.context.headers
        ip = (
            headers.get("Cf-Connecting-Ip")
            or headers.get("X-Forwarded-For", "local").split(",")[0].strip()
        )
        country = headers.get("Cf-Ipcountry", "unknown")
        ua = headers.get("User-Agent", "unknown")
        # 精簡 User-Agent 避免單行過長
        user_agent = ua[:80]
    except Exception:
        pass

    return {
        "sid": st.session_state["_audit_session_id"],
        "ip": ip,
        "country": country,
        "ua": user_agent,
    }


def log_event(action: str, detail: str = "", dedup_key: str | None = None):
    """
    寫入一筆存取紀錄。
    - action: 事件類型，例如 AUTH_SUCCESS, AUTH_FAILED, VIEW_CASE, DOWNLOAD
    - detail: 具體內容，例如 case_id=335
    - dedup_key: 若有指定，同一個 session 內連續重複相同 detail 時不會重複洗版
    """
    if dedup_key is not None:
        state_key = f"_audit_last_{dedup_key}"
        if st.session_state.get(state_key) == detail:
            return
        st.session_state[state_key] = detail

    info = get_visitor_info()
    msg = (
        f"{action:<12} | SID:{info['sid']} | IP:{info['ip']} ({info['country']}) "
        f"| {detail}"
    )
    if action in ("AUTH_SUCCESS", "AUTH_FAILED"):
        msg += f" | UA:{info['ua']}"

    _get_logger().info(msg)
    print(msg)  # 同步顯示在 tmux / 終端機視窗