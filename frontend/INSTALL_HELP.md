# Frontend Installation Help

## Why is it slow?

Electron is a large package (~200-300MB). The first-time installation downloads:
- Electron framework (~200MB)
- Chromium binaries
- Node.js binaries
- Dependencies

This can take 5-15 minutes depending on your internet connection.

## Options

### Option 1: Wait for Current Install (Recommended)

The installation is running. Just wait for it to complete.

**Check progress:**
```bash
cd frontend-app/electron
ps aux | grep npm  # Should show npm install running
```

**Estimated time:** 5-15 minutes (one-time only)

### Option 2: Speed Up Installation

If it's taking too long, cancel and use faster settings:

```bash
# 1. Cancel current installation
cd frontend-app/electron
pkill -f "npm install"

# 2. Clear any partial downloads
rm -rf node_modules package-lock.json

# 3. Use faster npm settings
npm install --prefer-offline --no-audit --no-fund
```

### Option 3: Skip Frontend (Use API Only)

If you just want to test the backend:

```bash
# Start only backend
cd backend
./start_backend.sh

# Query via curl
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "show images", "k": 4}'

# Or use API docs
open http://localhost:8000/api/docs
```

### Option 4: Install Electron Globally (Faster for Multiple Projects)

```bash
# Install Electron globally (one time)
npm install -g electron

# Then in frontend-app/electron
npm install --no-optional

# Run directly
electron .
```

## Check Installation Status

```bash
cd frontend-app/electron

# Check if npm is running
ps aux | grep "npm install"

# Check download size so far
du -sh node_modules 2>/dev/null || echo "Not created yet"

# Check npm logs
tail -f ~/.npm/_logs/*-debug-0.log
```

## After Installation Completes

You'll see:
```
added 82 packages in 5m
```

Then you can run:
```bash
npm start
```

## Troubleshooting

### "Installation stuck"
- Check internet connection
- Try: `rm -rf node_modules package-lock.json && npm install`
- Use different registry: `npm install --registry=https://registry.npmmirror.com`

### "EACCES permission error"
```bash
sudo chown -R $USER:$USER ~/.npm
npm install
```

### "Out of space"
- Electron needs ~500MB free space
- Check: `df -h .`
- Clear npm cache: `npm cache clean --force`

## Alternative: Use Pre-installed Electron

If you have Chrome or VS Code installed, you could:

1. **Use Web Version** (No Electron needed)
   ```bash
   cd frontend-app/src
   python3 -m http.server 3000
   # Open: http://localhost:3000
   ```

2. **Use Browser DevTools**
   ```bash
   # Just open the HTML file
   google-chrome frontend-app/src/index.html
   ```

## Current Status

Your installation IS running. Process ID: 599867

**Recommendation:** Let it finish (5-10 more minutes). It's a one-time install.

Once done, subsequent starts will be instant:
```bash
cd frontend-app
./start_frontend.sh  # Starts in < 1 second
```
