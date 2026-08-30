from logging.handlers import RotatingFileHandler

import logging
from dotenv import load_dotenv

load_dotenv()

# 模块级 logger：供其他模块直接 import 使用
logger = logging.getLogger(__name__)

def setup_logging(level= logging.INFO,log_file="app.log"):
    root = logging.getLogger()
    if root.handlers:
        return
    fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file_h = RotatingFileHandler(log_file,maxBytes = 10*1024*1024,backupCount = 5,encoding='utf-8' )
    file_h.setFormatter(fmt)
    root.addHandler(file_h)
    root.setLevel(level)

    for lib_name in ["httpx", "uvicorn", "uvicorn.access", "uvicorn.protocols.http"]:
        lib_logger = logging.getLogger(lib_name)
        lib_logger.setLevel(logging.WARNING)