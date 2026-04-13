---
title: "Phase 05 protocol lock progress"
description: "Ghi nhận chốt protocol chỉnh notebook phase_05 và trạng thái phase hiện tại."
type: journal
created: 2026-03-30
---

# Phase 05 protocol lock progress

**Date**: 2026-03-30 11:22
**Severity**: High
**Component**: `notebooks/phase-05v2-temporal-integration.ipynb`
**Status**: Ongoing

## What Happened
Chúng ta đã khóa protocol cho phase_05 để dừng vòng lặp thử-sai không kiểm soát. Các thay đổi đã chốt: rollback FPN main path về baseline ổn định, bật Adaptive Wing theo conditional branch, giữ selection metric chỉ theo val `mAP50(P)`, chạy final test theo one-shot lock, và tắt toàn bộ post-test exploratory cells để không làm bẩn kết luận.

## The Brutal Truth
Phần đau nhất là team đã mất thời gian vì các nhánh thử nghiệm sau test làm nhiễu quyết định, nhìn như “tiến bộ” nhưng không tái lập được. Cảm giác rất mệt vì phải quay lại kỷ luật thực nghiệm cơ bản: khóa protocol trước, tối ưu sau. Không có chuyện “thử thêm chút nữa” sau khi đã test chốt.

## Technical Details
- Rollback: bỏ FPN khỏi main training path (giữ nhánh baseline chính để so sánh sạch).
- Loss: dùng **Adaptive Wing conditional** thay vì áp cứng toàn pipeline.
- Model selection: **val-only** theo `mAP50(P)`; không dùng test metric để chọn checkpoint.
- Final evaluation: **test one-shot lock** (chỉ 1 lần ở cuối).
- Notebook hygiene: disable các cell exploratory sau test để tránh rò rỉ quyết định.

## What We Tried
- Trước đó có thử biến thể FPN mở rộng trên main path, nhưng kết quả không ổn định theo Pose metric.
- Có chạy exploratory cell sau test để kiểm tra nhanh; cách này bị loại vì phá protocol và làm khó truy vết nguyên nhân.

## Root Cause Analysis
Root cause là thiếu kỷ luật protocol ở cuối pipeline: cho phép thay đổi sau test khiến tín hiệu đánh giá bị pha tạp. Nói thẳng: chúng ta ưu tiên tốc độ thử nghiệm hơn tính hợp lệ thống kê, và cái giá là mất niềm tin vào kết quả.

## Lessons Learned
- Khóa thứ tự: train/val selection -> one-shot test -> stop.
- Chỉ một selection metric chính (`mAP50(P)`) cho toàn phase.
- Exploratory chỉ được phép trước khi khóa test, không phải sau.

## Next Steps
- Owner: notebook maintainer phase_05 (team Nhom4).
- Hôm nay: giữ notebook ở trạng thái lock, không mở lại cell exploratory sau test.
- Sau khi có artifact run mới: cập nhật journal kết quả thực nghiệm và quyết định go/no-go.

## Phase Status
- **Phase 01**: Complete
- **Phase 02**: Complete
- **Phase 03**: In progress (đang chờ artifact run thực nghiệm)
