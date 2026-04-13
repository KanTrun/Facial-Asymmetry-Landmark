---
title: "Phase 05 plan lock and design"
description: "Chốt hướng sửa notebook phase_05: rollback FPN, Adaptive Wing, val-only model selection."
type: journal
created: 2026-03-30
---

# Phase 05 plan lock and design

## Context
User yêu cầu chỉnh notebook phase_05 để tăng độ chính xác, loại trạng thái plateau và tránh sai lệch đánh giá.

## What happened
- Đã phân tích log epoch 52-61 và xác nhận plateau.
- Đã xác nhận FPN hiện tại làm giảm Pose mAP50 so với student baseline.
- Đã chốt design với user:
  - rollback FPN khỏi train path chính
  - dùng Adaptive Wing cho keypoint loss
  - chọn winner theo VAL Pose mAP50
  - test chỉ chạy 1 lần cuối
  - 3 run có kiểm soát
- Đã tạo plan implementation mới:
  - `plans/260330-1034-phase05-notebook-correction/plan.md`
  - `phase-01-lock-protocol-and-clean-execution-path.md`
  - `phase-02-integrate-adaptive-wing-loss.md`
  - `phase-03-run-matrix-and-winner-selection.md`

## Decisions
- KPI chính cố định: Pose mAP50.
- Không dùng test split để chọn best checkpoint.
- Ưu tiên khả năng quy kết nguyên nhân: mỗi run chỉ đổi một cụm biến.

## Next
- Bước tiếp: implement theo 3 phase trong plan đã tạo.
- Sau implement: chạy matrix 3 run, chốt winner bằng val metric, rồi test one-shot.

## Unresolved questions
- Adaptive Wing dùng paper-default hay tune nhẹ từ đầu.
- Dùng 1 seed hay 2 seed để giảm variance khi so Run2/Run3.
