# ภาพอ้างอิง UI

ไฟล์เหล่านี้ดึงจาก `E:\LocalFlow-AI-Studio-setup.exe` รุ่น 0.3.0 ตามคำขอให้หน้าเว็บ Colab ใกล้เคียงแอปต้นฉบับ

- `localflow-logo.png`: ไอคอน 32 × 32 ของแอป
- `image-banner.webp`: ภาพแบนเนอร์โหมด Image
- `video-banner.png`: เฟรมแรกของแบนเนอร์ First/Last ย่อเป็นความกว้าง 480 พิกเซล ใช้กับโหมดวิดีโอ
- `upscale-banner.png`: เฟรมแรกของแบนเนอร์ Upscale ย่อเป็นความกว้าง 480 พิกเซล

แบนเนอร์ในพอร์ตใช้ภาพนิ่ง ส่วนแอป Windows ใช้วิดีโอในบางโหมด `tools/sync_notebook_ui.mjs` ฝังภาพทั้งหมดในโน้ตบุ๊ก จึงเปิดบน Colab ได้ด้วยไฟล์ `.ipynb` ไฟล์เดียว
