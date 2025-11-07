# 🎬 AutoResolve - Personal Video Editor

**Your personal AI-powered video editing assistant for DaVinci Resolve 20.2.2 using Python + Lua automation**

> AutoResolve is intentionally single-user. Never attempt to bolt on multi-user accounts, shared timelines, or collaboration layers—every feature maps to the verified Resolve API surface in `RESOLVE_API_COMPLETE_VERIFIED.md`.

---

## ⚡ Quick Start (2 Steps!)

### 1. Start the App
```bash
python backend_service_final.py
```

### 2. Open in Browser
```
http://localhost:8000
```

**That's it!** 🎉 No authentication, no configuration needed.

---

## 🎯 What Does It Do?

AutoResolve automatically edits your videos using AI:

1. **Upload** your video (drag & drop or browse)
2. **Watch** it process in real-time
3. **Download** the edited timeline

### Features:
- 🔇 **Silence Detection** - Removes boring silent parts
- 🎬 **Scene Analysis** - Identifies key moments
- 📽️ **B-roll Selection** - Suggests overlay footage
- ⚡ **Timeline Generation** - Creates edit-ready timeline
- 📦 **Export** - EDL, FCPXML, JSON formats

---

## 🖥️ System Requirements

- **Python:** 3.11+
- **RAM:** 2GB minimum
- **Disk:** 20GB free space
- **OS:** macOS, Linux, or Windows

---

## 📁 Supported Video Formats

- MP4
- MOV
- AVI
- MKV
- WebM

**Max file size:** 2GB (configurable)

---

## 🛠️ Troubleshooting

### App won't start?
```bash
# Check if port 8000 is in use
lsof -ti:8000

# Kill existing process
lsof -ti:8000 | xargs kill -9

# Try again
python backend_service_final.py
```

### Video upload fails?
- Check file size (max 2GB by default)
- Ensure video format is supported
- Check disk space

### Processing stuck?
- Check terminal logs for errors
- Restart the backend
- Try a smaller video first

---

## 📊 Performance

- **Processing Speed:** ~2x real-time factor
- **Typical 5-min video:** ~2.5 minutes to process
- **Memory Usage:** ~1-2GB during processing

---

## 🔒 Security Note

**This app is configured for PERSONAL USE ONLY**

✅ **Safe to use:**
- On localhost (127.0.0.1)
- On your local network
- Behind a firewall

❌ **DO NOT:**
- Expose to the internet without authentication
- Share your local URL publicly
- Run on public servers without security

**To access remotely (safely):**
```bash
# Use SSH tunnel
ssh -L 8000:localhost:8000 your-computer

# Then access on remote machine
http://localhost:8000
```

---

## 📦 File Locations

### Uploads
```
/Users/hawzhin/Hawedit/uploads/
```

### Exports
```
/Users/hawzhin/Hawedit/exports/
```

### Database
```
/Users/hawzhin/Hawedit/timeline_db/timeline.db
```

### Logs
Check terminal output or:
```
/tmp/backend_*.log
```

---

## 🎨 GUI Features

### Modern Interface
- 🌑 Dark theme for comfortable viewing
- 📱 Responsive design (works on tablets)
- 🎯 Drag & drop upload
- 📊 Real-time progress tracking
- 📋 Live processing log

### Processing Stages
Watch your video progress through:
1. 🔇 Silence Detection
2. 🎬 Scene Analysis
3. 📽️ B-roll Selection
4. ⚡ Timeline Generation

---

## 🔧 Optional Configuration

All configuration is **OPTIONAL** for personal use. The app works out-of-the-box!

But if you want to customize, edit `env.example`:

```bash
# Copy example
cp env.example .env

# Edit settings
nano .env
```

### Common Customizations:

**Change upload directory:**
```bash
UPLOAD_DIR=/path/to/your/uploads
```

**Change export directory:**
```bash
EXPORT_DIR=/path/to/your/exports
```

**Add more allowed video locations:**
```bash
ALLOWED_MEDIA_ROOTS=/Users/you/Videos,/Users/you/Downloads
```

**Adjust log level:**
```bash
LOG_LEVEL=DEBUG  # For more detailed logs
LOG_LEVEL=ERROR  # For less noise
```

---

## 📖 Export Formats

### EDL (Edit Decision List)
Standard format for professional editing software

**Use with:**
- Adobe Premiere Pro
- DaVinci Resolve
- Final Cut Pro
- Avid Media Composer

### FCPXML
Native Final Cut Pro format

**Use with:**
- Final Cut Pro X
- Motion
- Compressor

### JSON
Programmatic access to timeline data

**Use for:**
- Custom integrations
- Data analysis
- Automation scripts

---

## 🚀 Advanced Usage

### Process Multiple Videos
Upload one at a time through GUI, or use API:

```bash
# Upload
curl -X POST http://localhost:8000/api/upload \
  -F "file=@video1.mp4"

# Process (use path from upload response)
curl -X POST http://localhost:8000/api/pipeline/start \
  -H "Content-Type: application/json" \
  -d '{"video_path":"/path/to/uploaded/video.mp4"}'
```

### API Documentation
Full API docs available at:
```
http://localhost:8000/docs
```

### Batch Processing
For multiple videos, write a simple script:

```bash
#!/bin/bash
for video in *.mp4; do
  echo "Processing $video..."
  # Upload and process each video
done
```

---

## 💡 Tips & Tricks

### For Best Results:
1. **Use good source video** - HD or better
2. **Ensure clear audio** - AI works better with clean sound
3. **Shorter is faster** - Test with 1-2 min clips first
4. **Check exports** - Review timeline before final edit

### Performance Optimization:
1. **Close other apps** - Free up RAM
2. **Use SSD storage** - Faster processing
3. **Update Python** - Latest version performs best
4. **Clear old uploads** - Free disk space regularly

---

## 🐛 Known Issues (Minor)

### WebSocket Connection
- **Status:** Not critical
- **Impact:** Falls back to polling
- **Workaround:** None needed, app works fine

### Progress Bar
- **Status:** May stick at 0%
- **Impact:** Cosmetic only
- **Workaround:** Check live log instead

### Demo Authentication
- **Status:** Can be ignored
- **Impact:** GUI shows auth error in console
- **Workaround:** Already disabled, error is harmless

---

## 📚 Documentation

### Detailed Docs:
- **Full Audit Report:** `PRODUCTION_AUDIT_REPORT.md`
- **Deployment Guide:** `DEPLOYMENT_CHECKLIST.md`
- **Environment Setup:** `env.example`
- **API Docs:** http://localhost:8000/docs

### Quick Ref:
- **This File:** Quick start guide
- **AUDIT_SUMMARY.txt:** Overall status
- **README.md:** Project overview

---

## 🎓 Learn More

### Understanding the Pipeline:

**1. Silence Detection**
- Analyzes audio track
- Identifies speech vs. silence
- Creates keep/cut segments

**2. Scene Analysis**
- Uses AI (V-JEPA) for visual understanding
- Detects scene changes
- Identifies key moments

**3. B-roll Selection**
- Matches contextual footage
- Suggests overlay clips
- Enhances storytelling

**4. Timeline Generation**
- Combines all analysis
- Creates edit-ready timeline
- Exports in professional formats

---

## ❓ FAQ

**Q: Do I need to install anything else?**
A: No, if `python backend_service_final.py` starts successfully, you're good!

**Q: Can I use this commercially?**
A: Check your license. This is configured for personal use.

**Q: Will my videos be uploaded anywhere?**
A: No! Everything runs locally on your machine.

**Q: How do I update the app?**
A: Pull latest changes from git, reinstall dependencies if needed.

**Q: Can I run this on a server?**
A: Yes, but add authentication first for security.

**Q: What AI models does it use?**
A: V-JEPA for video, CLIP for embeddings, custom models for editing.

**Q: Is my data private?**
A: Yes! All processing happens on your local machine.

---

## 🆘 Support

### Something Not Working?

1. **Check the logs** - Terminal output has details
2. **Restart the app** - Fixes most issues
3. **Check disk space** - Need room for processing
4. **Try smaller video** - Test with a short clip

### Still Stuck?

Check these files for more info:
- `AUDIT_SUMMARY.txt` - Overall status
- `PRODUCTION_AUDIT_REPORT.md` - Detailed analysis
- `/tmp/backend_*.log` - Detailed logs

---

## 📈 Stats

After using AutoResolve, check your stats:

```bash
# View processing history
sqlite3 timeline_db/timeline.db "SELECT * FROM timelines;"

# Check uploads
ls -lh uploads/

# Check exports
ls -lh exports/
```

---

## 🎉 Enjoy!

Your personal AI video editor is ready to use!

**Just run it and start creating!** 🎬✨

```bash
python backend_service_final.py
```

Open: **http://localhost:8000**

---

**AutoResolve v3.2** | Personal Edition | No Authentication Required
