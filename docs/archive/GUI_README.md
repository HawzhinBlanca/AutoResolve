# 🎨 AutoResolve GUI

**Beautiful, modern web interface for the single-user AutoResolve Resolve 20.2.2 assistant (Python + Lua powered)**

> Designed for exactly one operator controlling DaVinci Resolve 20.2.2. Please do not add multi-user, account, or collaboration UI flows.

---

## ✨ Features

### 🎬 **Drag & Drop Upload**
- Drag video files directly into the browser
- Or click to browse and select
- Supports MP4, MOV, AVI, MKV, WebM
- Max file size: 2GB

### ⚡ **Real-time Processing**
- Live progress bar with percentage
- Stage-by-stage indicators:
  - 🔇 Silence Detection
  - 🎬 Scene Analysis
  - 📽️ B-roll Selection
  - ⚡ Timeline Generation
- WebSocket connection for instant updates
- Live processing log with timestamps

### 📊 **Results Dashboard**
- Performance metrics:
  - Real-time Factor (RTF)
  - Processing Time
  - Timeline Clips Count
  - Memory Usage
- Timeline preview with all clips
- Start/end times for each clip

### 💾 **Export Options**
- Export as **EDL** (Edit Decision List)
- Export as **FCPXML** (Final Cut Pro)
- Export as **JSON** (Raw data)
- One-click download

---

## 🚀 Getting Started

### 1. Start the Backend
```bash
python backend_service_final.py
```

### 2. Open in Browser
Navigate to: **http://localhost:8000**

### 3. Process a Video
1. **Upload**: Drag & drop or click to browse
2. **Wait**: Watch real-time progress
3. **Review**: See metrics and timeline
4. **Export**: Download in your preferred format

---

## 🎨 Design

### Color Scheme
- **Primary Gradient**: #667eea → #764ba2
- **Dark Theme**: Modern, easy on the eyes
- **Smooth Animations**: Professional feel

### Layout
- **Responsive**: Works on desktop and tablet
- **Single Page**: No navigation needed
- **State-based**: Clear visual states for each step

### Technology
- **Pure JavaScript**: No framework dependencies
- **WebSocket**: Real-time updates
- **Fetch API**: Modern HTTP requests
- **CSS3**: Gradients, animations, flexbox/grid

---

## 📋 File Structure

```
static/
├── index.html       # Main HTML structure
├── css/
│   └── style.css    # All styles with animations
└── js/
    └── app.js       # Application logic & API integration
```

---

## 🔧 API Endpoints Used

### File Upload
```http
POST /api/upload
Content-Type: multipart/form-data

Body: video file
```

### Start Processing
```http
POST /api/pipeline/start
Content-Type: application/json

Body: { "video_path": "path/to/video.mp4" }
```

### WebSocket Updates
```
ws://localhost:8000/ws/{task_id}
```

### Export
```http
POST /api/export/{format}?task_id={task_id}
GET /api/export/{format}/{task_id}  # Download
```

---

## 🎯 User Flow

```
1. Landing Page
   ↓
2. Drag & Drop Video
   ↓
3. Upload (with progress)
   ↓
4. Processing (live updates)
   ├─ Silence Detection
   ├─ Scene Analysis
   ├─ B-roll Selection
   └─ Timeline Generation
   ↓
5. Results Dashboard
   ├─ Metrics
   ├─ Timeline Preview
   └─ Export Options
```

---

## 🔍 Features in Detail

### 1. Upload Section
- **Visual Feedback**: Hover effects, drag-over state
- **File Validation**: Type and size checks
- **Error Handling**: Clear error messages

### 2. Processing Section
- **Progress Bar**: Smooth animations
- **Stage Indicators**: Visual progress through pipeline
- **Live Log**: Timestamped events
- **Cancel Button**: Stop processing anytime

### 3. Results Section
- **Metric Cards**: Hover animations
- **Timeline List**: Scrollable, formatted times
- **Export Buttons**: Icon + label, clear actions

### 4. Error Handling
- **Friendly Messages**: Non-technical language
- **Retry Option**: Easy recovery
- **Logging**: All errors logged for debugging

---

## 🎨 Customization

### Change Colors
Edit `static/css/style.css`:
```css
:root {
    --primary: #667eea;        /* Main color */
    --secondary: #764ba2;      /* Accent color */
    --bg-primary: #0f172a;     /* Background */
    --text-primary: #f1f5f9;   /* Text color */
}
```

### Modify Animations
```css
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-10px); }
}
```

### Add Features
Edit `static/js/app.js` to:
- Add new API endpoints
- Customize WebSocket handling
- Extend export options
- Add video preview

---

## 📱 Responsive Design

### Desktop (1400px+)
- Full layout with all features
- 4-column metrics grid
- Wide timeline preview

### Tablet (768px - 1400px)
- Adjusted spacing
- 2-column metrics grid
- Readable on medium screens

### Mobile (< 768px)
- Stacked layout
- 2x2 metrics grid
- Full-width buttons
- Optimized touch targets

---

## 🚀 Performance

### Fast Loading
- No external dependencies
- Inline SVG icons
- Optimized CSS
- Minimal JavaScript

### Real-time Updates
- WebSocket for instant feedback
- Status polling as fallback
- Smooth progress animations
- Efficient DOM updates

---

## 🎊 What You Get

✅ **Professional UI** - Modern, beautiful design
✅ **Real-time Feedback** - Know what's happening
✅ **Easy to Use** - Drag & drop simplicity
✅ **Fully Functional** - Complete workflow
✅ **Responsive** - Works on any screen
✅ **No Setup** - Just open and use

---

## 🔗 Links

- **GUI**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **WebSocket**: ws://localhost:8000/ws/{task_id}

---

*Built with ❤️ for AutoResolve v3.2*
