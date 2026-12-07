"""Central configuration: paths, label names, severity & response playbooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
DB_PATH = ROOT / "sentinel.db"
BUNDLE_PATH = MODEL_DIR / "sentinel_bundle.joblib"
SAMPLE_CSV = DATA_DIR / "sample" / "sample_flows.csv"

LABEL_COL = "Label"
BENIGN = "BENIGN"
RANDOM_STATE = 42
MIN_CLASS_ROWS = 5  # attack classes with fewer rows can't be learned/split reliably

# Columns that describe *who talked to whom* (not used as ML features).
# "Destination Port" is deliberately NOT here: it is a useful model feature.
META_COLS = [
    "Flow ID", "Source IP", "Source Port", "Destination IP",
    "Protocol", "Timestamp",
]

# Raw CSV column -> normalized result column
META_RENAME = {
    "Flow ID": "flow_id",
    "Source IP": "src_ip",
    "Source Port": "src_port",
    "Destination IP": "dst_ip",
    "Destination Port": "dst_port",
    "Protocol": "protocol",
    "Timestamp": "timestamp",
}

PROTOCOL_NAMES = {1: "ICMP", 6: "TCP", 17: "UDP"}

SERVICES = {
    21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP",
    110: "POP3", 123: "NTP", 135: "RPC", 139: "NetBIOS", 143: "IMAP",
    443: "HTTPS", 445: "SMB", 1433: "MSSQL", 3306: "MySQL", 3389: "RDP",
    5900: "VNC", 8080: "HTTP-Alt", 8443: "HTTPS-Alt",
}

SEVERITY = {
    BENIGN: "None",
    "DDoS": "Critical",
    "Heartbleed": "Critical",
    "Infiltration": "Critical",
    "Web Attack - Sql Injection": "Critical",
    "DoS Hulk": "High",
    "DoS GoldenEye": "High",
    "DoS slowloris": "High",
    "DoS Slowhttptest": "High",
    "Bot": "High",
    "FTP-Patator": "High",
    "SSH-Patator": "High",
    "Web Attack - Brute Force": "High",
    "Web Attack - XSS": "Medium",
    "PortScan": "Medium",
}
DEFAULT_ATTACK_SEVERITY = "High"
SEVERITY_ORDER = ["None", "Medium", "High", "Critical"]

# Short, practical response guidance shown in the security report.
RECOMMENDATIONS = {
    "DDoS": "Enable upstream rate limiting / scrubbing, review CDN or WAF protections, and block offending source ranges.",
    "DoS Hulk": "Rate-limit HTTP requests per client, enable WAF request-flood rules, and cache dynamic pages.",
    "DoS GoldenEye": "Limit keep-alive abuse, set strict request timeouts and enable connection limits per IP.",
    "DoS slowloris": "Lower header/body read timeouts, cap concurrent connections per IP, and front the app with a reverse proxy.",
    "DoS Slowhttptest": "Tighten read timeouts and minimum data-rate rules on the web server or load balancer.",
    "PortScan": "Block the scanning source, review exposed services, and close ports that don't need to be public.",
    "FTP-Patator": "Disable FTP if unused, enforce account lockout, and require key- or MFA-based authentication.",
    "SSH-Patator": "Disable password logins, use key-based auth, deploy fail2ban-style lockouts and restrict SSH by IP.",
    "Bot": "Isolate the affected hosts, inspect outbound connections for C2 beacons, and run endpoint malware scans.",
    "Web Attack - Brute Force": "Add login throttling/CAPTCHA, enforce MFA, and monitor failed-login spikes.",
    "Web Attack - XSS": "Apply output encoding, a strict Content-Security-Policy, and WAF XSS rules.",
    "Web Attack - Sql Injection": "Use parameterized queries, least-privilege DB accounts and WAF SQLi rules; audit the database.",
    "Infiltration": "Treat as a possible breach: isolate hosts, rotate credentials and begin incident response.",
    "Heartbleed": "Patch OpenSSL immediately, then rotate TLS keys and certificates.",
}
DEFAULT_RECOMMENDATION = "Investigate the flagged flows, contain the source, and review related logs."
