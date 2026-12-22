"""Display names and synonym merges for canonical skills."""

# canonical name in the data -> canonical name used in the dashboard
SYNONYMS = {
    "node js": "nodejs", "vue js": "vuejs", "go": "golang",
    "object oriented programming": "oop", "presentation skills": "presenting",
    "tiếng nhật": "japanese", "quản lý công việc": "task management",
    "tích hợp hệ thống": "system integration", "phối hợp": "teamwork",
    "phối hợp đội nhóm": "teamwork", "đào tạo": "training",
    "làm tài liệu": "documentation", "đọc hiểu tài liệu kỹ thuật": "reading technical documents",
    "đọc hiểu tài liệu": "reading technical documents",
    "chuyển đổi số": "digital transformation", "chứng khoán": "securities",
    "quản trị mạng": "network administration", "công cụ ai": "ai tools",
    "ra quyết định": "decision making", "bảo mật thông tin": "information security",
    "truyền đạt": "communication", "hệ thống": "systems", "hệ thống cntt": "it systems",
    "tự động hóa": "automation", "ví điện tử": "e-wallets",
    "chăm sóc khách hàng": "customer service", "khai phá dữ liệu": "data mining",
    "kiểm thử thủ công": "manual testing", "quản lý kho": "warehouse management",
    "tư vấn giải pháp": "solution consulting", "máy chủ": "servers",
    "hệ thống máy chủ": "servers", "mạng cơ bản": "basic networking",
    "phần mềm doanh nghiệp": "enterprise software", "vận hành game": "game operations",
    "thu thập yêu cầu": "requirements gathering", "phân tích game": "game analysis",
    "phân tích và xử lý vấn đề": "problem solving",
}

_DISPLAY = {
    "ci cd": "CI/CD", "restful api": "REST API", "javascript": "JavaScript",
    "typescript": "TypeScript", "postgresql": "PostgreSQL", "mysql": "MySQL",
    "nosql": "NoSQL", "mongodb": "MongoDB", "reactjs": "React", "nodejs": "Node.js",
    "vuejs": "Vue.js", "next js": "Next.js", "nestjs": "NestJS", "net": ".NET",
    "tcp ip": "TCP/IP", "gitlab ci": "GitLab CI", "github": "GitHub", "gitlab": "GitLab",
    "github actions": "GitHub Actions", "github copilot": "GitHub Copilot",
    "power bi": "Power BI", "ui ux": "UI/UX", "rabbitmq": "RabbitMQ", "pytorch": "PyTorch",
    "tensorflow": "TensorFlow", "fintech": "FinTech", "devops": "DevOps", "mlops": "MLOps",
    "golang": "Go", "ms office": "MS Office", "windows server": "Windows Server",
    "logic thinking": "Logical thinking", "analytical": "Analytical thinking",
    "system thinking": "Systems thinking", "presenting": "Presentation skills",
    "sql server": "SQL Server", "spring boot": "Spring Boot", "e commerce": "E-commerce",
    "elasticsearch": "Elasticsearch", "langchain": "LangChain", "fastapi": "FastAPI",
    "react native": "React Native", "vmware": "VMware", "websocket": "WebSocket",
    "chatgpt": "ChatGPT", "scikit learn": "scikit-learn", "iso 27001": "ISO 27001",
    "linux unix": "Linux/Unix", "cloudformation": "CloudFormation", "powerpoint": "PowerPoint",
    "ai tools": "AI tools", "ai agent": "AI agents", "ai testing": "AI testing",
    "api testing": "API testing", "it support": "IT support", "it systems": "IT systems",
    "looker studio": "Looker Studio", "banking financial services": "Financial services",
    "solid": "SOLID", "argocd": "Argo CD", "bigquery": "BigQuery", "dynamodb": "DynamoDB",
}
_ACRONYMS = {
    "sql", "aws", "gcp", "html", "css", "api", "ai", "erp", "oop", "php", "sdlc", "ccna",
    "ccnp", "llm", "crm", "json", "pmp", "etl", "rag", "dns", "uml", "jwt", "saas", "elk",
    "mcsa", "mvvm", "mvc", "iot", "c", "nlp", "dhcp", "vpn", "bi", "sap", "plc", "qa", "ios",
    "xml", "jquery", "vba", "cspo", "kvm", "dax", "ssis", "ssrs", "seo", "ux", "ui", "b2b",
    "ceh", "siem", "cissp", "soc", "waf", "oscp", "bim", "cisa", "cism", "edr", "olap", "oltp", "gis",
    "jsp", "jpa", "orm", "mes", "wms", "iam", "ec2", "s3", "rds", "eks", "ecs", "spi", "i2c", "uart",
    "rtos", "mqtt", "http", "https", "tdd", "ddd", "bdd", "sre", "brd", "srs", "bpmn", "toeic",
    "ielts", "lan", "wan", "vlan", "ospf", "bgp", "udp", "ssl", "tls", "sso", "erd", "ssas",
}
_MIXED = {"ios": "iOS", "jquery": "jQuery", "saas": "SaaS", "iot": "IoT", "openai": "OpenAI", "dbt": "dbt"}


def pretty(name: str) -> str:
    """'ci cd' -> 'CI/CD', 'machine learning' -> 'Machine learning'."""
    if name in _DISPLAY:
        return _DISPLAY[name]
    words = [_MIXED.get(w) or (w.upper() if w in _ACRONYMS else w) for w in name.split(" ")]
    if words[0] == name.split(" ")[0] and words[0] not in _MIXED:
        words[0] = words[0][:1].upper() + words[0][1:]
    return " ".join(words)
