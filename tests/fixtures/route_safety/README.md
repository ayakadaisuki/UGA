# Route safety historical frames

The original frame geometry is preserved and the UID strip is covered. JPEG recompression can change correlation scores slightly. Run `python -m unittest tests.test_walk_replay` without opening a window or contacting a model. The mock actions test the controller and give no measurement of model accuracy or ground truth about physical support.

| Fixture | Source run | Saved frame |
|---|---|---|
| ledge_spawn_79m.jpg | session-2rgcuu9c | movement-4z8pa1y4/frame-001.jpg |
| ledge_spawn_pfy_cold.jpg | session-pfyltcsa | movement-gydg4mvm/frame-001.jpg |
| ledge_spawn_pfy.jpg | session-pfyltcsa | movement-qdm17l0t/frame-001.jpg |
| ledge_reference_041.jpg | qwen4-jwrngl1i | 041-after.jpg |
| ledge_reference_043.jpg | qwen4-jwrngl1i | 043-after.jpg |
| main_bridge_068.jpg | qwen4-jwrngl1i | 068-after.jpg |
| ledge_qoder_v3.jpg | session-sz1kawa8 | movement-_h3xp3zc/frame-001.jpg |
| ledge_qoder_v4_look.jpg | session-by_bzilq | movement-5cgz4wkk/action-001.jpg |
| ledge_qoder_v5_glow.jpg | session-jhrclo9t | movement-32d7vu9f/frame-001.jpg |
| ledge_qoder_v5_still.jpg | session-jhrclo9t | movement-a3nn124t/frame-001.jpg |
| ledge_qoder_v6_early.jpg | session-_dam81rw | movement-4ji7mfbd/frame-001.jpg |
| ledge_qoder_v6_glow.jpg | session-_dam81rw | movement-oa7z7ymd/frame-001.jpg |
| ledge_qoder_v7_d.jpg | session-rtlw43pc | movement-dw3vx7m2/frame-001.jpg |
| ledge_qoder_v7_w.jpg | session-rtlw43pc | movement-kavnf9hw/frame-001.jpg |
| ledge_qoder_v7_glow_live.jpg | observations-hcuh2t1v | 3f5ec5d171ac467e9a40df2095663003.jpg |
| ledge_qoder_v7_glow_live_second.jpg | observations-hcuh2t1v | d3733c93ca6547a2bc4c55ac172a3827.jpg |
| ledge_qoder_v7_pre_glow_still.jpg | observations-hcuh2t1v | 27d37639a929400bb49d65878ec411b4.jpg |
| ledge_qoder_v7_post_glow_still.jpg | observations-hcuh2t1v | 8e6b6f2f4ac84aac9c75bb32f82e9ead.jpg |

The two v7 captures show a standing character without the bright effect. Both keep the three near-ground strips unknown even though the narrower foot band looks clear. The original reports measured 0.135 and 0.123. JPEG replays use a range to account for compression. The separate 043 capture is the historical minimap reference at index 1 for this group of views.

`ground_occluded` uses a separate pixel test, not the `near_ground` verdict: in the foreground patch (x=.39–.61, y=.69–.79), more than one third of V-channel pixels must exceed the median of the lower floor patch (x=.30–.43, y=.80–.86) by over 80. On the saved v6 effect frames the ratio is about .388–.449; v5 glow is about .398 and the v5 still/v7 standing controls are about .118–.130 after JPEG decoding. The v7 report's 0.123–0.135 values are from the pre-serialization capture. This gap is deliberate: lowering the cutoff to match ordinary standing captures would label the still controls as foreground occlusion. Keep their `uneven_floor`/unknown-ground fail-closed result distinct from positive evidence of a bright effect.

The Qoder v7 read-only animation sampling added two live glow frames and before/after still controls. Original observation ratios were .473/.465 during the effect and .142/.144 without it; the redacted JPEG fixtures remeasure about .451–.468 and .137–.143. The replay checks both the positive label transition and the same `before_model` D/W handoff, with zero model calls or actions, on each frame.

The two pfy frames came from separate one-batch previews. The replay deliberately feeds them to a single two-batch delegation to test the idle limit. Qoder v4/v5/v6 frames pair locked-walk handoffs and pure-camera views for examining the same high ledge, including wait-effect and no-effect comparisons. The v6 early frame is a false-safe regression: `floor_sim` is near .50 while foreground occlusion exceeds 40%. The bridge variants only change a narrow band below the minimap.
