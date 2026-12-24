import io, json, re, sqlite3
from pathlib import Path
import ollama
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageFilter, ImageOps, ImageStat
from ultralytics import YOLO

BASE = Path(__file__).parent
NGUONG = 0.6  # ngưỡng tin cậy, chỉnh lại sau khi thử
HUONG_DAN = {
    "nhua": "Đổ hết, tráng sơ, bóp dẹp.",
    "giay": "Giữ khô, gỡ băng keo, gấp phẳng.",
    "kim_loai": "Đổ hết, tráng sơ, bóp dẹp nếu được.",
    "thuy_tinh": "Rửa, để riêng, không làm vỡ.",
    "khac": "Không trộn vào đồ tái chế.",
}

best = BASE / "best.pt"
model = YOLO(str(best)) if best.exists() else None  # chưa train thì chỉ dùng Ollama
llm = ollama.Client(timeout=120)
app = FastAPI()

def db(sql, args=()):
    con = sqlite3.connect(BASE / "ecoscan.db")
    with con:
        rowid = con.execute(sql, args).lastrowid
    con.close()
    return rowid

db("CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, label TEXT, conf REAL, "
   "source TEXT, fixed TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP)")

def hoi_ollama(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    prompt = ("Vật rác chính trong ảnh làm bằng gì? Nếu là túi rác lẫn nhiều loại, "
            "hộp xốp hoặc đồ bẩn dính thức ăn thì trả lời khac. "
            "Chỉ trả lời đúng một từ trong: "
            "nhua, giay, kim_loai, thuy_tinh, khac, khong_ro.")
    try:
        r = llm.chat(model="qwen2.5:3b", think=False, options={"temperature": 0},
                     messages=[{"role": "user", "content": prompt, "images": [buf.getvalue()]}])
        text = (r.message.content or "").lower()
        print("Ollama trả lời:", repr(text))
        found = [k for k in [*HUONG_DAN, "khong_ro"] if re.search(rf"\b{k}\b", text)]
        return found[0] if len(found) == 1 else "khong_ro"
    except Exception as e:
        print("Lỗi Ollama:", e)
        return "khong_ro"

@app.get("/")
def home():
    return FileResponse(BASE / "index.html")

@app.post("/scan")
def scan(file: UploadFile = File(...)):
    try:
        img = ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
    except Exception:
        raise HTTPException(400, "File không phải ảnh")
    img.thumbnail((1024, 1024))
    gray = img.convert("L")
    if ImageStat.Stat(gray).mean[0] < 40:
        raise HTTPException(400, "Ảnh quá tối, hãy chụp lại")
    if ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0] < 50:
        raise HTTPException(400, "Ảnh quá mờ, hãy chụp lại")

    label, conf, source = "khong_ro", 0.0, "yolo"
    if model:
        res = model(img, imgsz=640, verbose=False)[0]
        if len(res.boxes):
            top = max(res.boxes, key=lambda b: float(b.conf))
            label, conf = res.names[int(top.cls)], float(top.conf)
    if conf < NGUONG or label not in HUONG_DAN:
        label, source = hoi_ollama(img), "ollama"

    sid = db("INSERT INTO scans(label, conf, source) VALUES(?,?,?)", (label, conf, source))
    return {"id": sid, "label": label, "source": source,
            "conf": conf if source == "yolo" else None,
            "huong_dan": HUONG_DAN.get(label)}

@app.post("/fix")
def fix(id: int = Form(...), label: str = Form(...)):
    if label not in HUONG_DAN:
        raise HTTPException(400, "Nhãn không hợp lệ")
    db("UPDATE scans SET fixed=? WHERE id=?", (label, id))
    return {"huong_dan": HUONG_DAN[label]}

@app.get("/points")
def points():
    return json.loads((BASE / "diem.json").read_text(encoding="utf-8"))
