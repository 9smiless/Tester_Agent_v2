import os
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent

# 模型配置（全部通过环境变量注入，严禁在代码中硬编码任何密钥或公网地址）
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "")
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-max")

# 持久化 Checkpointer 配置：未配置 REDIS_URL 时自动回退到 MemorySaver（本地零依赖可跑）
REDIS_URL = os.getenv("REDIS_URL", "")

# 沙箱允许读取的根目录（默认仅限项目 temp_repos 目录，防止越权读宿主机敏感文件）
TEMP_DIR = Path(os.getenv("TEMP_DIR", str(BASE_DIR / "temp_repos"))).resolve()
ALLOWED_ROOT = Path(os.getenv("ALLOWED_ROOT", str(BASE_DIR))).resolve()

# 限制单文件大小、克隆数量与最大轮次，防止上下文爆炸和资源耗尽
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(64 * 1024)))
MAX_LISTED_FILES = int(os.getenv("MAX_LISTED_FILES", "120"))
MAX_REVIEW_FINDINGS = int(os.getenv("MAX_REVIEW_FINDINGS", "20"))
ALLOWED_GIT_HOSTS = {"github.com", "gitee.com"}
