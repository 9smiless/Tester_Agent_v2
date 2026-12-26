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

# 多模型路由与降级配置（可选：简单步骤走本地 vLLM 或小模型，高危安全审查/核验走大模型）
FAST_MODEL = os.getenv("FAST_MODEL", "")
FAST_BASE_URL = os.getenv("FAST_BASE_URL", QWEN_BASE_URL)
FAST_API_KEY = os.getenv("FAST_API_KEY", QWEN_API_KEY)
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "")
FALLBACK_BASE_URL = os.getenv("FALLBACK_BASE_URL", QWEN_BASE_URL)
FALLBACK_API_KEY = os.getenv("FALLBACK_API_KEY", QWEN_API_KEY)
ENABLE_MODEL_ROUTING = os.getenv("ENABLE_MODEL_ROUTING", "false").lower() in {"1", "true", "yes"}

# LLM Gateway 稳定性治理参数
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
CIRCUIT_BREAKER_THRESHOLD = int(os.getenv("CIRCUIT_BREAKER_THRESHOLD", "3"))
CIRCUIT_BREAKER_COOLDOWN_S = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_S", "30"))
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_RPM", "60"))

# 持久化 Checkpointer 配置：未配置 REDIS_URL 时自动回退到 MemorySaver（本地零依赖可跑）
REDIS_URL = os.getenv("REDIS_URL", "")

# 上下文工程与项目长期记忆配置
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "6000"))
MEMORY_DB_PATH = Path(os.getenv("MEMORY_DB_PATH", str(BASE_DIR / "data" / "project_memory.db"))).resolve()
ENABLE_HITL = os.getenv("ENABLE_HITL", "false").lower() in {"1", "true", "yes"}

# 沙箱允许读取的根目录（默认仅限项目 temp_repos 目录，防止越权读宿主机敏感文件）
TEMP_DIR = Path(os.getenv("TEMP_DIR", str(BASE_DIR / "temp_repos"))).resolve()
ALLOWED_ROOT = Path(os.getenv("ALLOWED_ROOT", str(BASE_DIR))).resolve()

# 限制单文件大小、克隆数量与最大轮次，防止上下文爆炸和资源耗尽
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(64 * 1024)))
MAX_LISTED_FILES = int(os.getenv("MAX_LISTED_FILES", "120"))
MAX_REVIEW_FINDINGS = int(os.getenv("MAX_REVIEW_FINDINGS", "20"))
ALLOWED_GIT_HOSTS = {"github.com", "gitee.com"}
