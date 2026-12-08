#!/bin/bash
# EC2 user data for the SUBTEXT web demo (Ubuntu 24.04).
# Paste this whole file into "Advanced details -> User data" when launching the instance.
# It installs Python, clones the public repo, installs SUBTEXT + the web app, and runs it on port 80 as a service.
# Progress log on the instance: /var/log/subtext-setup.log
set -euxo pipefail
exec > /var/log/subtext-setup.log 2>&1

REPO=https://github.com/24f3003188/subtext.git

apt-get update -y
apt-get install -y python3 python3-venv python3-pip git

# 2 GB swap so page rendering never runs out of memory on a small instance
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

useradd -m -s /bin/bash subtext || true
sudo -u subtext git clone --depth 1 "$REPO" /home/subtext/subtext
cd /home/subtext/subtext
sudo -u subtext python3 -m venv .venv
sudo -u subtext .venv/bin/pip install --upgrade pip
sudo -u subtext .venv/bin/pip install -e . -r app/requirements.txt

cat > /etc/systemd/system/subtext.service <<'EOF'
[Unit]
Description=SUBTEXT web demo
After=network-online.target

[Service]
User=subtext
WorkingDirectory=/home/subtext/subtext
Environment=PORT=80
Environment=HOST=0.0.0.0
Environment=SUBTEXT_CACHE=/home/subtext/cache
AmbientCapabilities=CAP_NET_BIND_SERVICE
ExecStart=/home/subtext/subtext/.venv/bin/python app/app.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now subtext
echo "SUBTEXT demo started on port 80"
