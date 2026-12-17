# Deploying the SUBTEXT web demo on AWS EC2

The site has two pages, served by one small FastAPI server (`app/app.py`):

* `/` is the landing page (`site/index.html`, styled after the Sift template).
* `/app` is the working prototype: a live claim-file generator with the orb button, an explorer for the 320 showcase
  documents with every model's saved answer, and the results.

It calls no model and needs no API key. The instance downloads the code from the public GitHub repo, so
**push `app/`, `site/` and `deploy/` to GitHub first**.

## 1. Launch the instance (AWS console, about 5 minutes)

1. Open **EC2 → Instances → Launch instances**. Any region works; pick one close to the evaluators (e.g. Mumbai,
   `ap-south-1`).
2. **Name:** `subtext-demo`
3. **AMI:** Ubuntu Server 24.04 LTS (64-bit x86)
4. **Instance type:** `t3.medium` (2 vCPU, 4 GB, about $0.04 per hour; around $1 a day from your credits).
   `t3.small` also works but the live generator is slower.
5. **Key pair:** "Proceed without a key pair" is fine (you can still get a shell with EC2 Instance Connect), or pick
   an existing one.
6. **Network settings → Edit:**
   * Auto-assign public IP: **Enable**
   * Security group: create a new one and tick **Allow HTTP traffic from the internet** (port 80).
     Keep "Allow SSH" if you want a shell.
7. **Storage:** 16 GB gp3.
8. **Advanced details → User data:** paste the whole of [`deploy/ec2-user-data.sh`](ec2-user-data.sh).
9. Click **Launch instance**.

## 2. Give it a fixed address (recommended)

The public IP changes if the instance is stopped. To keep the link stable:
**EC2 → Elastic IPs → Allocate Elastic IP address → Allocate**, then **Actions → Associate Elastic IP address →**
choose `subtext-demo` → **Associate**. (Free while it is attached to a running instance.)

## 3. Open it

Setup takes about 3-5 minutes after launch (installing Python packages). Then open:

```
http://<your-elastic-or-public-ip>/
```

That is the link for the form (or `http://<ip>/app` to send evaluators straight to the prototype). The first build
on a new setting takes about 20-40 s; a repeated setting and an explorer document that has already been opened load
instantly.

## Checking or fixing it

Connect with **EC2 → the instance → Connect → EC2 Instance Connect → Connect**, then:

```bash
sudo tail -n 50 /var/log/subtext-setup.log     # did setup finish? last line: "SUBTEXT demo started on port 80"
sudo systemctl status subtext                   # is the app running?
sudo journalctl -u subtext -n 50                # app errors
```

Update to the latest code after a new push:

```bash
sudo -u subtext git -C /home/subtext/subtext pull && sudo systemctl restart subtext
```

## Optional: HTTPS link

The plain `http://IP` link works. For an `https://` address with no domain, use Caddy and the free `sslip.io`
name for your IP: the IP with dashes instead of dots, so `13.233.1.2` becomes `13-233-1-2.sslip.io`.

1. Attach an Elastic IP first (step 3 above). The name is tied to the IP, and without one the IP changes when the
   instance stops.
2. In the security group, add inbound rule HTTPS, port 443, source `0.0.0.0/0`. Keep port 80 open: Caddy needs it
   to get the certificate.
3. Open a shell: EC2 console, select the instance, Connect, EC2 Instance Connect, Connect. If that fails, add an
   inbound SSH rule (port 22) and try again.
4. Move the app off port 80 so Caddy can use it:

   ```bash
   sudo sed -i 's/PORT=80/PORT=7860/' /etc/systemd/system/subtext.service
   sudo systemctl daemon-reload && sudo systemctl restart subtext
   curl -s localhost:7860/api/meta | head -c 100
   ```

   The last line should print some JSON.
5. Install Caddy:

   ```bash
   sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl
   curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
   curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
   sudo apt-get update && sudo apt-get install -y caddy
   ```

6. Point Caddy at the app. This looks up your public IP and builds the name for you:

   ```bash
   IP=$(curl -s https://checkip.amazonaws.com); NAME=$(echo "$IP" | tr . -).sslip.io
   printf "$NAME {\n\treverse_proxy localhost:7860\n}\n" | sudo tee /etc/caddy/Caddyfile
   sudo systemctl restart caddy; echo "Your link: https://$NAME/"
   ```

7. Open the link it printed. The first load can take up to a minute while Caddy gets the certificate.
   If it does not load, `sudo journalctl -u caddy -n 50` shows why.

After this the plain `http://IP` address no longer shows the site; use the https link.

## Cost and shutdown

`t3.medium` costs about $0.04 per hour from the credits. After the hackathon: **Instances → Terminate**, and
**Elastic IPs → Release** (an Elastic IP left unattached is billed).

## Run it locally instead

```powershell
.venv\Scripts\pip install -r app\requirements.txt
.venv\Scripts\python app\app.py      # then open http://localhost:7860 and http://localhost:7860/app
```
