# Deploy — run the bot 24/7 on an Azure VM

This gets `poll.py` running forever on a cheap cloud VM so you get Telegram
pings on market moves even when your laptop is closed.

> Azure resource-group names are **case-insensitive**. Never create/delete a
> group whose name might collide with one you already own — Azure treats
> `prediction-bot-rg` and `PREDICTION-BOT-RG` as the SAME group. Use a distinct
> name (e.g. `predictionbotrg`) to be safe.

## 1. Create the VM (one time)

```bash
# from your laptop, with the Azure CLI logged in (az login)
az group create --name predictionbotrg --location southeastasia

az vm create \
  --resource-group predictionbotrg \
  --name prediction-bot \
  --image Ubuntu2204 \
  --size Standard_B1s \          # free-tier eligible, true 24/7
  --admin-username azureuser \
  --ssh-key-values ~/.ssh/id_ed25519.pub \
  --nsg-rule SSH

# note the publicIpAddress printed above
```

If you created the SSH key on the laptop *after* the VM, inject it:

```bash
az vm user update --resource-group predictionbotrg --name prediction-bot \
  --username azureuser --ssh-key-value "$(cat ~/.ssh/id_ed25519.pub)"
```

Connect:

```bash
ssh -i ~/.ssh/id_ed25519 azureuser@<PUBLIC_IP>
```

## 2. Get the code on the VM

The repo is private, so clone with a **read-only** GitHub PAT (scope `repo`
only) — the token can read code, not change or delete anything:

```bash
cd /home/azureuser
git clone https://<PAT>@github.com/srawal-me/prediction-market.git
cd prediction-market
pip3 install -r requirements.txt
```

(If you skip git, scp the source files straight from your laptop — they are
`fetch_markets.py signal_engine.py notify.py poll.py README.md`.)

## 3. Add your Telegram credentials (NEVER commit these)

The bot's `.env` holds your Telegram token + chat id. Keep it on the VM only —
it is gitignored, so it never reaches GitHub or this chat.

Easiest: copy your laptop's already-working `.env` to the VM:

```bash
# from your laptop
scp -i ~/.ssh/id_ed25519 prediction-market/.env \
    azureuser@<PUBLIC_IP>:/home/azureuser/prediction-market/.env
```

Or create it on the VM directly:

```bash
cd /home/azureuser/prediction-market
cat > .env << 'EOF'
TELEGRAM_TOKEN=123456:ABC-your-token
TELEGRAM_CHAT_ID=987654321
EOF
```

Test the wiring (you should get a ping on your phone):

```bash
python3 poll.py --test-telegram
```

## 4. Run it as a systemd service (survives reboots, auto-restarts)

```bash
sudo tee /etc/systemd/system/polymarket-bot.service > /dev/null << 'EOF'
[Unit]
Description=Polymarket edge-seeking bot (poll.py)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=azureuser
WorkingDirectory=/home/azureuser/prediction-market
ExecStart=/usr/bin/python3 poll.py --interval 60 --polls 0 --telegram
Restart=always
RestartSec=10
StandardOutput=append:/home/azureuser/prediction-market/bot.log
StandardError=append:/home/azureuser/prediction-market/bot.log

[Install]
WantedBy=multi-user.target
EOF

sudo chown -R azureuser:azureuser /home/azureuser/prediction-market
sudo systemctl daemon-reload
sudo systemctl enable --now polymarket-bot.service
```

`--polls 0` = run forever. The bot polls every 60s, diffs prices, fires
`PRICE_MOVE` / `RAPID_MOVE` / `ASK_DISLOCATION` to Telegram.

## 5. Operate it

```bash
sudo systemctl status polymarket-bot.service   # is it alive?
sudo journalctl -u polymarket-bot.service -f    # live logs
tail -f /home/azureuser/prediction-market/bot.log
sudo systemctl stop  polymarket-bot.service     # pause
sudo systemctl start polymarket-bot.service     # resume
```

## 6. Update the code later

```bash
cd /home/azureuser/prediction-market
git pull origin main
sudo systemctl restart polymarket-bot.service
```

(Or scp the changed file, then `sudo systemctl restart polymarket-bot.service`.)

## Honest caveats

- `MOMENTUM` and `INCONSISTENCY` are dead on this feed (Polymarket self-
  arbitrages; 1h deltas are near-flat). The real edge is the **live move**
  catching in `poll.py`.
- True `ASK_DISLOCATION` (real cashable bid>ask gap) is rare — often 0. That's
  honest, not a bug.
- The bot only *watches*. It does not place trades. Turning signals into orders
  needs a Polymarket account + CLOB API key + USDC (see README / trade notes).
