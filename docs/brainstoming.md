# Brainstorming Cho Bao Cao Du An

## 1. Muc dich tai lieu

Tai lieu nay khoa mot narrative duy nhat de viet bao cao cho du an `Facial Asymmetry Detection for Stroke/Bell's Palsy`.

Muc tieu:

- giu bao cao dong nhat voi `README.md`, runtime, roadmap, changelog
- tranh ke theo phase cu lam bao cao tu mau thuan
- xac dinh claim nao duoc phep viet, claim nao phai tranh
- xac dinh luong chinh de viet `Mo dau -> Phuong phap -> Ket qua -> Ban luan -> Ket luan`

Tai lieu nay khong dung de ke lai moi nhanh thu nghiem lich su. No dung de chot luong chinh chinh xac nhat cho bao cao.

---

## 2. Van de trung tam cua du an

Du an huong toi bai toan:

> Xay dung he thong computer vision real-time de phat hien bat doi xung khuon mat phuc vu sang loc ho tro danh gia Stroke va Bell's Palsy thong qua 68 facial landmarks, asymmetry scoring, guided voluntary movement protocol, va giao dien demo thoi gian thuc.

Hay nho: day la bai toan `screening support / research prototype`, khong phai bai toan `medical diagnosis deployment`.

---

## 3. Luong chinh duy nhat nen dung trong bao cao

Neu chi duoc phep dung mot luong de ke toan bo du an, dung luong nay:

1. Bai toan thuc te: can mot he thong phat hien bat doi xung khuon mat co the chay real-time.
2. Chuan hoa du lieu facial landmarks va training pipeline.
3. Train teacher baseline de xac dinh moc accuracy.
4. Distill sang student nhe hon de huong toi runtime/mobile.
5. Refine detector va chon winner bang metric pose tren validation.
6. Thu nghiem temporal refinement cho video de giam nhieu landmark.
7. Dua detector winner vao asymmetry engine hinh hoc.
8. Chay guided protocol cho resting, smile, eye closure, frown.
9. Hien thi score, severity, overlay, va thong diep huong dan tren Gradio demo.

Day la luong chinh xac nhat vi no khop voi:

- `README.md`
- `demo/gradio_app.py`
- `docs/development-roadmap.md`
- `docs/project-changelog.md`

---

## 4. Hai nhanh phai tach ro trong bao cao

Bao cao phai tach thanh 2 nhanh, nhung van nam trong mot cau chuyen thong nhat.

### 4.1 Nhanh nghien cuu mo hinh

- Phase 01: dataset setup va preprocessing
- Phase 02: baseline teacher training
- Phase 03: knowledge distillation
- Phase 04: FPN detector refinement va model selection
- Phase 05: temporal refinement thu nghiem

### 4.2 Nhanh ung dung he thong

- resting asymmetry scoring
- voluntary movement analysis
- movement protocol state machine
- clinical interpretation layer
- Gradio runtime

Neu khong tach 2 nhanh nay, bao cao se roi vao loi rat de bi hoi dong bat:

- luc dau ke theo model-training phases
- luc sau lai nhay sang clinical modules nhu phase tiep theo
- ket qua la numbering va logic bi vo

---

## 5. Contract chinh phai khoa trong moi phan bao cao

Day la nhung cau phai duoc giu nhat quan tu dau toi cuoi:

- `Phase 04 FPN` la detector authoritative hien tai.
- `Phase 05` la temporal refiner / denoiser thu nghiem.
- `Phase 05` chi la `overlay-only refinement` trong runtime live.
- `Phase 05` khong thay the detector Phase 04.
- `Phase 05` khong duoc claim la bang chung tang `mAP`.
- Resting score la `Sunnybrook-inspired resting score`, khong phai full Sunnybrook hoan chinh.
- Lop clinical interpreter tong hop muc cao van ton tai, nhung live UI hien tai chua fuse phan judgment cuoi bang module nay.

Chi can mot chuong viet sai 1 trong cac cau tren la bao cao se lech khoi repo hien tai.

---

## 6. Cach dinh nghia vai tro tung phase

### Phase 01

Dat nen du lieu va label. Nhac manh viec sua format label, lam sach mau corrupt, va tao split hop le.

### Phase 02

Tao teacher baseline du manh de xac dinh upper bound accuracy va lam nguon distillation.

### Phase 03

Nen model de dat trade-off `accuracy <-> efficiency`, phuc vu huong real-time/mobile.

### Phase 04

La phase ra quyet dinh detector cuoi cung. File bao cao phai chot ro day la winner hien tai.

### Phase 05

Chi la phase nghien cuu temporal refinement cho video. Gia tri cua no nam o NME / jitter / denoising signal, khong nam o detector ranking.

---

## 7. Thong diep lon cua du an

Thong diep nen dung khi mo dau, tom tat, va ket luan:

> Du an da xay dung mot pipeline computer vision real-time cho facial asymmetry screening, bat dau tu facial landmark detector, toi uu hoa qua teacher-student compression va FPN refinement, thu nghiem temporal refinement cho video, roi chuyen hoa landmarks thanh asymmetry metrics va guided clinical-style assessment trong mot web demo hoan chinh.

Thong diep nay manh vi no gom du:

- deep learning
- optimization / deployment thinking
- geometric reasoning
- clinical-style scoring
- he thong demo thuc te

---

## 8. Cac ket qua nen nhan manh

### 8.1 Detector

- Phase 02 teacher: `mAP50 = 0.6743`
- Phase 03 student standalone: `mAP50 = 0.5509`
- Phase 04 validation ranking:
  - `fpn_phase04 = 0.6090`
  - `student_phase03 = 0.5768`
  - `baseline_phase04 = 0.4918`

### 8.2 Temporal refinement

- Ban khoa 2026-04-01: jitter giam manh nhung frame-wise NME xau di
- Rerun 2026-04-04: NME cai thien tu `0.2002 -> 0.1384`, nhung jitter gate van fail
- Ket luan an toan: promising temporal refiner / denoiser signal, chua du de promote vao canonical path

### 8.3 Runtime

- co Gradio web demo
- co stable neutral resting score
- co guided protocol: resting -> smile -> eye closure -> frown
- co voluntary asymmetry metrics va severity headline

---

## 9. Cac claim duoc phep viet

- he thong phuc vu `screening support`
- `research prototype`
- `Phase 04` la detector duoc chon cho runtime
- `Phase 05` la temporal refinement thu nghiem
- asymmetry scoring la he thong hinh hoc giai thich duoc
- resting score la `Sunnybrook-inspired`

---

## 10. Cac claim khong duoc viet

- khong viet: `he thong chan doan dot quy`
- khong viet: `san sang trien khai lam sang`
- khong viet: `Phase 05 cai thien do chinh xac detector`
- khong viet: `Phase 05 la model chinh`
- khong viet: `day la full Sunnybrook automation`

Neu can viet manh hon, dung cach viet an toan hon:

- `ho tro sang loc`
- `nguyen mau nghien cuu`
- `temporal refiner / denoiser`
- `Sunnybrook-inspired resting scoring`

---

## 11. Cach xu ly lich su phase cu

Repo co dau vet cua cac narrative cu nhu:

- CBAM
- occlusion handling
- phase 06 / phase 07 theo nghia "module tiep theo"
- mot so tai lieu mo ta Phase 05 theo huong khong con hop contract hien tai

Cach xu ly dung:

- khong dua cac nhanh nay vao luong chinh
- neu can nhac, de thanh `historical experiments` hoac `appendix`
- tuyet doi khong de no lam thay doi ket luan chinh cua runtime hien tai

---

## 12. Khung chuong bao cao nen dung

### Chuong 1. Dat van de

- boi canh Stroke / Bell's Palsy
- tai sao bat doi xung khuon mat quan trong
- muc tieu va pham vi de tai

### Chuong 2. Co so ly thuyet

- facial landmarks
- YOLO pose estimation
- knowledge distillation
- FPN
- temporal refinement
- asymmetry scoring

### Chuong 3. Phuong phap

- dataset va preprocessing
- phase 01 -> 05
- asymmetry engine
- voluntary protocol
- runtime architecture

### Chuong 4. Ket qua va danh gia

- ket qua tung phase
- so sanh teacher / student / FPN winner
- temporal evaluation
- runtime behavior

### Chuong 5. Ban luan

- tai sao Phase 03 van can du diem thap hon
- tai sao Phase 04 la winner
- tai sao Phase 05 chua promote
- gioi han clinical validation

### Chuong 6. Ket luan va huong phat trien

- tong ket dong gop
- gioi han
- huong mo rong

---

## 13. Hinh va bang nen dua vao bao cao

Nen co:

- pipeline tong the tu webcam den score
- pipeline huan luyen phase 01 -> 05
- bang ranking detector
- bang temporal metrics
- hinh guided protocol
- hinh 68 landmarks
- hinh resting asymmetry scoring flow

Khong nen phi qua nhieu hinh vao cac nhanh thu nghiem da khong con canonical.

---

## 14. Cau tra loi ngan cho hoi dong

### Tai sao khong dung teacher luon?

Vi teacher la moc accuracy, nhung student + refinement moi phu hop muc tieu efficiency va runtime.

### Tai sao Phase 03 thap diem hon van can?

Vi Phase 03 giai bai toan compression va deployment readiness. No la buoc can de di tiep sang refinement.

### Tai sao Phase 05 khong dua vao model chinh?

Vi ket qua temporal chua vuot promotion gate. NME co cai thien, nhung jitter gate khong qua, nen khong du bang chung de dua vao canonical runtime path.

### Du an co y nghia lam sang den dau?

O muc screening support / research prototype. Chua du de claim diagnostic deployment vi thieu clinical validation tren benh nhan that.

---

## 15. Cau ket luan nen dung

> Gia tri lon nhat cua du an nam o viec ket hop duoc detector landmarks, trade-off efficiency, refinement theo thoi gian, asymmetry scoring hinh hoc, va guided assessment runtime thanh mot he thong screening prototype co narrative ky thuat ro rang va giai thich duoc.

---

## 16. Unresolved Questions

- Co the dua `historical experiments` vao phu luc neu can, nhung khong nen de trong luong chinh.
