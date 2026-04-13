# Chi Tiet Toan Bo Du An

## 1. Muc dich tai lieu

Tai lieu nay la `technical source of truth` de viet bao cao va doi chieu voi runtime hien tai.

Muc tieu:

- mo ta dung luong chinh cua du an
- tach ro `canonical flow` va `historical experiments`
- khoa contract giua detector, temporal module, asymmetry scoring, protocol, va UI
- tranh mo ta sai vai tro cua Phase 05 va Sunnybrook scoring

---

## 2. Canonical flow hien tai

Luong chinh dung de mo ta du an la:

```text
300W / 300VW
 -> preprocessing + label cleanup
 -> Phase 02 teacher baseline
 -> Phase 03 student distillation
 -> Phase 04 FPN detector refinement + winner selection
 -> Phase 05 temporal refinement experiments
 -> Phase 04 raw landmarks in runtime
 -> neutral resting-score stabilization
 -> voluntary movement protocol
 -> asymmetry metrics + severity headline
 -> Gradio web demo
```

Nhung diem khoa:

- `Phase 04 FPN` la detector authoritative hien tai.
- `Phase 05` la experimental temporal refiner / denoiser.
- Trong live runtime, `Phase 05` chi refine overlay, khong doi scoring source.
- Resting score la `Sunnybrook-inspired resting score`, khong phai full Sunnybrook hoan chinh.

Nhung narrative cu kieu `LSTM -> CBAM -> occlusion -> clinical as later production phases` khong con la luong chinh de viet bao cao.

---

## 3. Bai toan va muc tieu

### 3.1 Bai toan thuc te

Du an huong toi screening support cho:

- Stroke
- Bell's Palsy
- cac roi loan van dong co mat lien quan day than kinh VII

He thong can phat hien bat doi xung khuon mat o:

- trang thai nghi
- cuoi
- nham mat
- chau may / nhun may

### 3.2 Muc tieu ky thuat

He thong can giai quyet dong thoi:

1. tim 68 facial landmarks chinh xac
2. chay du nhanh cho real-time
3. bien landmarks thanh asymmetry metrics co y nghia
4. giu score neutral on dinh, khong nhay do frame xau
5. huong dan nguoi dung qua chuoi dong tac tu nguyen

---

## 4. Du lieu va preprocessing

### 4.1 Dataset chinh

- `300W`: landmark detection tren anh tinh
- `300VW`: temporal refinement tren video sequence

### 4.2 Dinh dang label

Sau preprocessing, moi nhan duoc dua ve YOLO pose format:

```text
[class cx cy w h x1 y1 v1 ... x68 y68 v68]
```

Tong cong `209` gia tri.

### 4.3 Van de da xu ly

Trong qua trinh chuan hoa du lieu, project da xu ly:

- label 137 cot
- label 205 cot
- label 209 cot
- mau corrupt / landmark ngoai mien hop le

Sau cleaning, tai lieu hien co ghi nhan:

- `4,431` mau hop le duoc giu lai
- `6` mau corrupt bi loai

Phase 01 co y nghia nen tang: neu label sai, toan bo phase sau deu mat gia tri.

---

## 5. Nhanh phat trien mo hinh

## 5.1 Phase 02 - teacher baseline

Muc dich:

- xac dinh moc accuracy ban dau
- kiem tra pipeline training
- tao teacher cho distillation

Thong tin chinh:

- model: `YOLO11s-pose`
- quy mo: `9.4M` params
- input: `640x640`
- staged training: `30 -> 50 -> 100 epochs`

Ket qua chot:

- pose `mAP50 = 0.6743`
- pose `mAP50-95 = 0.2443`
- precision `0.8923`
- recall `0.7124`
- box `mAP50 = 0.8900`

Vai tro:

- day la upper bound accuracy ban dau
- khong phai model cuoi cung cho runtime

## 5.2 Phase 03 - knowledge distillation

Muc dich:

- nen teacher thanh student nhe hon
- giam latency va model size
- giu lai chat luong landmark o muc hop ly

Teacher / student:

- teacher: `YOLO11s-pose`
- student: `YOLO11n-pose`

Loss tong hop trong tai lieu ky thuat:

```text
L_total = 1.0 * L_task + 0.6 * L_response + 0.4 * L_feature
```

Ket qua tong hop:

- params: `9.4M -> 2.5M`
- model size: `19MB -> 4.8MB`
- inference: `~15ms -> ~8ms`
- student standalone `mAP50 = 0.5509`
- student standalone `mAP50-95 = 0.1808`

Vai tro:

- giai bai toan efficiency
- tao nen cho refinement o Phase 04

## 5.3 Phase 04 - FPN detector refinement va model selection

Muc dich:

- phuc hoi / nang pose quality sau distillation
- so sanh cong bang cac detector candidate
- chon detector authoritative cho runtime

Metric khoa de chon winner:

- `metrics/mAP50(P)` tren `val`

Validation ranking hien tai:

- `fpn_phase04 = 0.6090`
- `student_phase03 = 0.5768`
- `baseline_phase04 = 0.4918`

Ket luan khoa:

- `Phase 04 FPN` la detector winner
- day la nguon raw landmarks authoritative trong runtime

## 5.4 Phase 05 - temporal refinement thu nghiem

Muc dich:

- khai thac ngu canh theo thoi gian
- giam nhieu landmark tren video
- danh gia temporal denoising signal

Vai tro dung:

- khong phai detector replacement
- khong phai bang chung tang `mAP`
- chi la temporal refinement experiment

Ket qua khoa 2026-04-01:

- jitter giam `27.45%`
- frame-wise NME xau di `47.13%`
- latency `0.588 ms`
- `no_drift_pass = true`

Ket qua rerun 2026-04-04:

- `raw_nme = 0.2002`
- `smooth_nme = 0.1384`
- cai thien `-30.86%`
- `frames_smoothed_better_ratio = 1.0`
- `mean_abs_shift = 0.0050`
- jitter: `0.0026661 -> 0.0026664`
- jitter gate fail
- `promotion_recommended = false`

Ket luan hien tai:

- Phase 05 cho tin hieu temporal refiner / denoiser tiem nang
- chua du dieu kien promote vao canonical runtime path

---

## 6. Resting asymmetry engine

## 6.1 Nguyen ly chung

He thong hien tai khong phai classifier end-to-end. No la he thong:

```text
landmarks
 -> hinh hoc noi tai khuon mat
 -> asymmetry metrics
 -> score / severity
```

## 6.2 He quy chieu noi tai cua mat

Tu 68 landmarks, runtime tinh:

```text
E_L = mean(left eye points)
E_R = mean(right eye points)
IOD = ||E_R - E_L||
```

Sau do xay 2 truc:

```text
u = truc ngang khuon mat
v = truc vuong goc
```

Y nghia:

- giam anh huong nghieng dau
- khong do asymmetry theo toa do tuyet doi
- do theo he quy chieu cua chinh khuon mat

## 6.3 Ba thanh phan asymmetry chinh

### Mouth

Runtime dung:

- chenh do cao hai goc mieng theo truc `v`
- chenh do rong doi xung theo truc `u`
- trong so dong theo `pose_context`
- noise floor dong theo `pose_context`

Tom tat cong thuc:

```text
mouth_asym_raw = weighted(mouth_droop, mouth_width_asym)
mouth_asym = max(0, mouth_asym_raw - mouth_noise_floor)
```

### Eye

Runtime do do mo mat trai / phai bang khoang cach mi tren - mi duoi theo truc `v`:

```text
eye_asym_raw = |left_opening - right_opening| / IOD
eye_asym = max(0, eye_asym_raw - eye_noise_floor)
```

### Brow

Runtime do chenh lech do cao brow-eye trai / phai:

```text
brow_asym_raw = |left_brow_height - right_brow_height| / IOD
brow_asym = max(0, brow_asym_raw - brow_noise_floor)
```

## 6.4 Nguong va he so dang dung trong code

Trong `clinical/asymmetry_metrics.py`:

- `EYE_THRESHOLD = 0.015`
- `MOUTH_THRESHOLD = 0.03`
- `BROW_THRESHOLD = 0.025`
- `EYE_MULTIPLIER = 90`
- `MOUTH_MULTIPLIER = 60`
- `BROW_MULTIPLIER = 70`
- `EYE_NOISE_FLOOR = 0.01`
- `MOUTH_NOISE_FLOOR = 0.015`
- `BROW_NOISE_FLOOR = 0.01`

Score tung thanh phan:

```text
feature_excess = max(0, asymmetry - threshold)
feature_score = max(0, 5 - feature_excess * multiplier_scaled)
```

Trong do `multiplier_scaled` con bi dieu chinh boi `quality`.

## 6.5 Sunnybrook-inspired score

Tong resting score duoc tinh:

```text
eye_score + mouth_score + brow_score + cheek_score
```

Trong code hien tai:

```text
cheek_score = 5.0
sunnybrook_resting = total in [0, 20]
total_score = sunnybrook_resting * 5
```

Luu y bat buoc:

- `cheek_score` hien la placeholder
- vi vay day chi la `Sunnybrook-inspired resting score`
- khong nen claim la full Sunnybrook implementation

## 6.6 Neutral resting-score stabilization

Runtime hien tai khong tin mot neutral frame don le. No dung lop resting tracker de fuse nhieu frame neutral on dinh.

Thong so khoa trong code:

- `history_size = 7`
- `min_ready_frames = 4`
- `min_quality = 0.45`
- `min_overall_confidence = 0.45`
- `min_critical_confidence = 0.30`
- `max_frame_shift = 0.03`
- `max_face_area_ratio = 0.32`
- `max_face_height_ratio = 0.78`
- `max_nose_offset = 0.16`
- `max_eye_balance = 0.16`

Dieu kien accept neutral frame:

- mat du chat luong
- confidence du cao
- mat khong qua gan camera
- pose du frontal
- khuon mat du on dinh qua cac frame

Neu frame du dieu kien:

- them vao history
- fuse bang median
- tinh lai resting metrics fused

Neu frame khong du dieu kien:

- giu score on dinh gan nhat
- khong de noisy frame lam score sap dot ngot

## 6.7 Context adjustment

Lop resting tracker con suy ra `capture_context`:

- `frontal-good`
- `close-face`
- `far-face`
- `mild-pose`

Tu context nay, runtime dieu chinh threshold va multiplier de:

- bot phat oan cho mat qua gan camera
- bot phat oan cho mat hoi xa
- bot phat oan cho pose lech nhe

Do do resting score hien tai phan anh runtime thuc te chinh xac hon ban scoring cu.

---

## 7. Voluntary movement metrics

Ba dong tac duoc danh gia:

- smile
- eye closure
- frown

Tat ca deu duoc normalize theo inter-ocular distance (iod).

### 7.1 Smile

Do do nang len cua hai goc mieng:

```text
left_elevation = (baseline_y_left - smile_y_left) / iod
right_elevation = (baseline_y_right - smile_y_right) / iod
asymmetry_ratio = |left_elevation - right_elevation|
```

### 7.2 Eye closure

Do muc giam palpebral fissure trai / phai:

```text
left_closure = (baseline_height - closed_height) / iod
right_closure = (baseline_height - closed_height) / iod
asymmetry_ratio = |left_closure - right_closure|
```

### 7.3 Frown

Do muc ha cung may:

```text
left_depression = (frown_y_left - baseline_y_left) / iod
right_depression = (frown_y_right - baseline_y_right) / iod
asymmetry_ratio = |left_depression - right_depression|
```

### 7.4 Severity thresholds

Trong `clinical/voluntary_movement_metrics.py`:

- `normal < 0.05`
- `mild < 0.10`
- `moderate < 0.20`
- `severe >= 0.20`

Affected side la ben chuyen dong it hon. Neu chenh lech < `0.05`, coi la symmetric.

---

## 8. Guided movement protocol

`clinical/movement_protocol.py` quan ly state machine:

```text
IDLE
 -> RESTING
 -> TRANSITION
 -> SMILE
 -> TRANSITION
 -> EYE_CLOSURE
 -> TRANSITION
 -> FROWN
 -> COMPLETE
```

Thong so dang dung:

- `hold_duration = 3.0s`
- `transition_duration = 2.0s`

Trong resting state:

- protocol capture baseline landmarks
- toi da 30 frame duoc giu cho baseline averaging
- baseline chi duoc finalize khi neutral score da `ready`

Validation movement:

- Smile: it nhat mot goc mieng di len > `0.05 iod`
- Eye closure: it nhat mot mat dong lai > `0.15 iod`
- Frown: it nhat mot brow ha xuong > `0.05 iod`

Quan trong:

- resting score duoc on dinh trong neutral phase
- sau khi roi khoi neutral phase, resting score bi freeze
- smile / eye closure / frown khong duoc phep ghi de resting score

---

## 9. Clinical interpretation layer

`clinical/clinical_interpreter.py` gom:

- resting symmetry
- smile severity
- eye closure severity
- frown severity

No:

- lay muc severity xau nhat
- suy ra affected branches
- sinh recommendation va confidence

Branch mapping:

- `Temporal (upper face)`: eye closure + frown
- `Zygomatic/Buccal (smile)`: smile

Luu y quan trong cho bao cao:

- module nay ton tai va hop ly de mo ta
- nhung live UI hien tai chua dung no de tao overall judgment cuoi
- live UI hien tai dua headline tu resting score va hien voluntary metrics rieng

---

## 10. Runtime Gradio hien tai

## 10.1 Runtime contract

`demo/gradio_app.py` mo ta ro:

- Phase 04 la scoring source authoritative
- Phase 05 la optional overlay smoother
- resting score duoc stabilize tren neutral frames va freeze trong guided movements

## 10.2 Luong xu ly tung frame

```text
webcam frame
 -> resize de tranh backlog
 -> YOLO Phase 04 inference
 -> raw 68 landmarks + confidences
 -> neutral resting tracker update
 -> protocol update
 -> voluntary metrics neu dang o movement states
 -> optional Phase 05 overlay smoothing
 -> render overlay + sidebar HTML
```

## 10.3 Co che giam lag

Runtime dang dung:

- `MAX_FRAME_WIDTH = 640`
- `TARGET_RENDER_FPS = 12`
- `MODEL_CONF_THRESHOLD = 0.25`
- `queue=False`, `trigger_mode="always_last"` cho stream
- throttle HTML refresh

Y nghia:

- uu tien do tre thap
- bo frame cu thay vi queue day
- phu hop live demo hon

## 10.4 Xu ly mat mat

Neu khong thay mat:

- tang `missed_face_streak`
- qua nguong thi reset temporal state va resting tracker
- UI hien canh bao `No face detected`

## 10.5 Phase 05 trong runtime

Phase 05 chi bat khi:

- co checkpoint temporal
- va set env `ENABLE_PHASE05_OVERLAY=1`

Temporal smoother:

- `window_size = 16`
- `min_warmup = 8`
- su dung `lookahead_frames` neu checkpoint co khai bao
- tra ve raw landmarks cho den khi du history

Neu smoother warm-up xong va co lookahead:

- overlay co the dung delayed frame
- `smooth_label` hien thi delay frame

Nhung scoring van bam theo:

- raw Phase 04 landmarks da align theo runtime contract

Do do:

- overlay dep hon khong duoc hieu nham la scoring source
- delay overlay khong duoc hieu nham la latency cua detector chinh

---

## 11. Tong hop ket qua quan trong nhat

- Phase 02 dat teacher baseline manh
- Phase 03 dat compression hieu qua cho runtime/mobile
- Phase 04 dat `mAP50(P)=0.6090` va la detector winner
- Phase 05 cho temporal denoising signal nhung fail jitter gate
- neutral resting score hien tai on dinh hon nho frame fusion va freeze logic
- runtime live da dong bo lai voi contract `Phase 04 authoritative / Phase 05 overlay-only`

---

## 12. Cach viet ket luan ky thuat cho bao cao

Co the dung doan ket sau:

> Sau chuoi preprocessing, baseline training, distillation, va detector refinement, he thong chot `Phase 04 FPN` lam detector authoritative cho runtime. `Phase 05` duoc giu o vai tro temporal refinement thu nghiem va chi duoc dung cho overlay trong live demo. Tren detector do, du an xay dung asymmetry engine hinh hoc, neutral-score stabilization, voluntary movement protocol, va giao dien Gradio de tao thanh mot screening prototype co the giai thich duoc.

---

## 13. Cac dieu khong duoc claim

- khong claim diagnostic deployment
- khong claim full Sunnybrook automation
- khong claim Phase 05 tang detector accuracy
- khong claim Phase 05 la canonical runtime path
- khong claim clinical validation tren benh nhan that da hoan tat

---

## 14. Unresolved Questions

- Khong co unresolved technical question nao can dua vao luong chinh. Neu can nhac lich su CBAM / occlusion, nen de o phu luc.
