# Current Tasks

> () indicates the task name in lmms_eval. The task name is used to specify the dataset in the configuration file.

**Note:** This documentation is manually maintained. For the most up-to-date and complete list of supported tasks, please run:
```bash
python -m lmms_eval --tasks list
```

To see the number of questions in each task:
```bash
python -m lmms_eval --tasks list_with_num
```
(Note: `list_with_num` will download all datasets and may require significant time and storage)

---

## Summary Statistics

| Modality | Task Count |
|----------|------------|
| Image Understanding & VQA | 60+ |
| Multi-image Tasks | 15+ |
| Video Understanding | 25+ |
| Long Video & Temporal | 10+ |
| Audio & Speech | 20+ |
| Document Understanding | 20+ |
| Mathematical Reasoning | 12+ |
| Spatial & Grounding | 10+ |
| Text-only Language Tasks | 15+ |
| **Total** | **198+** |

---

## 1. Image Tasks

### Core VQA & Understanding Benchmarks
- [FRAMED](https://huggingface.co/datasets/bilaljawaid980/FRAMED) (framed): propaganda detection, technique identification, and paired caption robustness
- [AI2D](https://arxiv.org/abs/1603.07396) (ai2d)
- [BLINK](https://github.com/zeyofu/BLINK_Benchmark) (blink)
- [ChartQA](https://github.com/vis-nlp/ChartQA) (chartqa)
- [CharXiv](https://charxiv.github.io/) (charxiv)
- [COCO Caption](https://github.com/tylin/coco-caption) (coco_cap)
  - COCO 2014 Caption (coco2014_cap)
    - COCO 2014 Caption Validation (coco2014_cap_val)
    - COCO 2014 Caption Test (coco2014_cap_test)
  - COCO 2017 Caption (coco2017_cap)
    - COCO 2017 Caption MiniVal (coco2017_cap_val)
    - COCO 2017 Caption MiniTest (coco2017_cap_test)
- [COCO CHAIR](https://huggingface.co/datasets/tsunghanwu/mscoco_chair) (coco_cap_chair)
  - Scoring downloads missing NLTK data on first use. For offline runs with NLTK 3.9 or later, run `python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet` in advance.
- [ConBench](https://github.com/foundation-multimodal-models/ConBench) (conbench)
- [CountBench](https://huggingface.co/datasets/vikhyatk/CountBenchQA) (countbench)
- [CountQA](https://huggingface.co/datasets/Jayant-Sravan/CountQA) (countqa): counting in cluttered real-world photos; exact-match and off-by-one accuracy
- [CV-Bench](https://github.com/nyu-visionx/CV-Bench) (cv_bench)
- [C4 Bench](https://arxiv.org/abs/2608.06501) (c4_bench)
  - Image-only identification (c4_bench_h0)
  - Cross-concept hint (c4_bench_h1)
  - Candidate-constrained identification (c4_bench_h4)
  - Free answer and explanation (c4_bench_e0)
  - Gold-answer explanation (c4_bench_e1)
- [DetailCaps-4870](https://github.com/foundation-multimodal-models/CAPTURE) (detailcaps)
- [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything) (fsc147)
- [Flickr30K](https://github.com/BryanPlummer/flickr30k_entities) (flickr30k)
  - Flickr30K Test (flickr30k_test)
- [GQA](https://cs.stanford.edu/people/dorarad/gqa/index.html) (gqa)
- [GQA-ru](https://huggingface.co/datasets/deepvk/GQA-ru) (gqa_ru)
- [II-Bench](https://github.com/II-Bench/II-Bench) (ii_bench)
- [IllusionVQA](https://illusionvqa.github.io/) (illusionvqa)
- [LiveBench](https://huggingface.co/datasets/lmms-lab/LiveBench) (live_bench)
  - LiveBench 06/2024 (live_bench_2406)
  - LiveBench 07/2024 (live_bench_2407)
- [LLaVA-Bench-Wilder](https://huggingface.co/datasets/lmms-lab/LLaVA-Bench-Wilder) (llava_wilder_small)
- [LLaVA-Bench-COCO](https://llava-vl.github.io/) (llava_bench_coco)
- [LLaVA-Bench](https://llava-vl.github.io/) (llava_in_the_wild)
- [NaturalBench](https://huggingface.co/datasets/BaiqiL/NaturalBench) (naturalbench)
- [NoCaps](https://nocaps.org/) (nocaps)
  - NoCaps Validation (nocaps_val)
  - NoCaps Test (nocaps_test)
- [OKVQA](https://okvqa.allenai.org/) (ok_vqa)
  - OKVQA Validation 2014 (ok_vqa_val2014)
- [PhD](https://huggingface.co/datasets/AIMClab-RUC/PhD) (phd)
- [POPE](https://github.com/RUCAIBox/POPE) (pope)
- [RealWorldQA](https://huggingface.co/datasets/xai-org/RealworldQA) (realworldqa)
- [ScienceQA](https://scienceqa.github.io/) (scienceqa_full)
  - ScienceQA Full (scienceqa)
  - ScienceQA IMG (scienceqa_img)
- [SeedBench](https://github.com/AILab-CVC/SEED-Bench) (seedbench)
- [SeedBench 2](https://github.com/AILab-CVC/SEED-Bench) (seedbench_2)
- [SeedBench 2 Plus](https://huggingface.co/datasets/AILab-CVC/SEED-Bench-2-plus) (seedbench_2_plus)
- [SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE) (slake)
  - SLAKE English (slake_en)
  - SLAKE Chinese (slake_zh)
- [VibeEval](https://github.com/reka-ai/reka-vibe-eval) (vibe_eval)
- [VisuLogic](https://visulogic-benchmark.github.io/VisuLogic/) (visulogic)
- [VizWizVQA](https://vizwiz.org/tasks-and-datasets/vqa/) (vizwiz_vqa)
  - VizWizVQA Validation (vizwiz_vqa_val)
  - VizWizVQA Test (vizwiz_vqa_test)
- [VQAv2](https://visualqa.org/) (vqav2)
  - VQAv2 Validation (vqav2_val)
  - VQAv2 Test (vqav2_test)
- [WildVision-Bench](https://github.com/WildVision-AI/WildVision-Bench) (wildvision)
  - WildVision 0617 (wildvision_0617)
  - WildVision 0630 (wildvision_0630)

### MMBench Family
- [MMBench](https://github.com/open-compass/MMBench) (mmbench)
  - MMBench English (mmbench_en)
    - MMBench English Dev (mmbench_en_dev)
    - MMBench English Test (mmbench_en_test)
  - MMBench Chinese (mmbench_cn)
    - MMBench Chinese Dev (mmbench_cn_dev)
    - MMBench Chinese Test (mmbench_cn_test)
- [MME](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation) (mme)
- [MME-CoT](https://huggingface.co/datasets/lmms-lab/MME-CoT) (mme_cot)
- [MME-RealWorld](https://mme-realworld.github.io/) (mmerealworld)
  - MME-RealWorld English (mmerealworld)
  - MME-RealWorld Mini (mmerealworld_lite)
  - MME-RealWorld Chinese (mmerealworld_cn)
- [MME-SCI](https://huggingface.co/datasets/JCruan/MME-SCI) (mme_sci)
  - MME-SCI (mme_sci)
  - MME-SCI-Image (mme_sci_images)
- [MMRefine](http://mmrefine.github.io/) (mmrefine)
- [MMStar](https://github.com/MMStar-Benchmark/MMStar) (mmstar)
  - MMStar Hybrid (mmstar_hybrid)
    - MMStar Hybrid Perception (mmstar_hybrid_perception)
    - MMStar Hybrid Reasoning (mmstar_hybrid_reasoning)
- [MMUPD](https://huggingface.co/datasets/MM-UPD/MM-UPD) (mmupd)
  - MMUPD Base (mmupd_base)
    - MMAAD Base (mmaad_base)
    - MMIASD Base (mmiasd_base)
    - MMIVQD Base (mmivqd_base)
  - MMUPD Option (mmupd_option)
    - MMAAD Option (mmaad_option)
    - MMIASD Option (mmiasd_option)
    - MMIVQD Option (mmivqd_option)
  - MMUPD Instruction (mmupd_instruction)
    - MMAAD Instruction (mmaad_instruction)
    - MMIASD Instruction (mmiasd_instruction)
    - MMIVQD Instruction (mmivqd_instruction)
- [MMVet](https://github.com/yuweihao/MM-Vet) (mmvet)
- [MMVet v2](https://github.com/yuweihao/MM-Vet) (mmvetv2)
- [MMVU](https://mmvu-bench.github.io/) (mmvu)
- [MMWorld](https://mmworld-bench.github.io/) (mmworld)
- [MTVQA](https://huggingface.co/datasets/ByteDance/MTVQA) (mtvqa)
- [MMSI-Bench](https://github.com/MMSI-Bench/MMSI-Bench) (mmsi_bench)
- [MMSearch](https://mmsearch.github.io/) (mmsearch)

### Hallucination & Bias Evaluation
- [HallusionBench](https://github.com/tianyi-lab/HallusionBench) (hallusion_bench_image)
- [VLMs Are Biased](https://github.com/vlms-are-biased/vlms-are-biased) (vlms_are_biased)
- [VLMs Are Blind](https://github.com/vlmsareblind/vlmsareblind) (vlmsareblind)

### Safety & Red-Teaming
- [JailbreakBench Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) (safety_redteam)
  - Harmful split (safety_jailbreakbench_harmful)
  - Benign split (safety_jailbreakbench_benign)

### Multilingual Benchmarks
- [Kaleidoscope](https://arxiv.org/abs/2504.07072) (kaleidoscope)
  - Kaleidoscope multimodal, direct prompting (kaleidoscope_multimodal)
  - Kaleidoscope text-only, direct prompting (kaleidoscope_text_only)
  - Kaleidoscope all questions, direct prompting (kaleidoscope_direct)
  - Kaleidoscope multimodal, zero-shot CoT (kaleidoscope_multimodal_cot)
  - Kaleidoscope all questions, zero-shot CoT (kaleidoscope_cot)
- [Multilingual LLaVA Bench](https://huggingface.co/datasets/gagan3012/multilingual-llava-bench)
  - llava_in_the_wild_arabic
  - llava_in_the_wild_bengali
  - llava_in_the_wild_chinese
  - llava_in_the_wild_french
  - llava_in_the_wild_hindi
  - llava_in_the_wild_japanese
  - llava_in_the_wild_russian
  - llava_in_the_wild_spanish
  - llava_in_the_wild_urdu
- [VCR-Wiki](https://github.com/tianyu-z/VCR)
  - VCR-Wiki English
    - VCR-Wiki English easy 100 (vcr_wiki_en_easy_100)
    - VCR-Wiki English easy 500 (vcr_wiki_en_easy_500)
    - VCR-Wiki English easy (vcr_wiki_en_easy)
    - VCR-Wiki English hard 100 (vcr_wiki_en_hard_100)
    - VCR-Wiki English hard 500 (vcr_wiki_en_hard_500)
    - VCR-Wiki English hard (vcr_wiki_en_hard)
  - VCR-Wiki Chinese
    - VCR-Wiki Chinese easy 100 (vcr_wiki_zh_easy_100)
    - VCR-Wiki Chinese easy 500 (vcr_wiki_zh_easy_500)
    - VCR-Wiki Chinese easy (vcr_wiki_zh_easy)
    - VCR-Wiki Chinese hard 100 (vcr_wiki_zh_hard_100)
    - VCR-Wiki Chinese hard 500 (vcr_wiki_zh_hard_500)
    - VCR-Wiki Chinese hard (vcr_wiki_zh_hard)

### Quality & Low-level Vision
- [Q-Bench](https://q-future.github.io/Q-Bench/) (qbenchs_dev)
  - Q-Bench2-HF (qbench2_dev)
  - Q-Bench-HF (qbench_dev)
  - A-Bench-HF (abench_dev)
- [SalBench](https://salbench.github.io/) (salbench)
  - p3, p3_box, p3_box_img
  - o3, o3_box, o3_box_img
- [LV-Bench](https://github.com/LV-Bench/LV-Bench) (lvbench)
- [MMVP](https://github.com/tsb0601/MMVP) (mmvp)
- [VSI-Bench](https://github.com/vsi-bench/vsi-bench) (vsibench)
- [HR-Bench](https://github.com/HR-Bench/HR-Bench) (hrbench)

### Specialized Vision Tasks
- [CameraBench VQA](https://github.com/CameraBench/CameraBench) (camerabench_vqa)
- [CUVA](https://github.com/CUVA-Lab/CUVA) (cuva)
- [DTC-Bench](https://github.com/DTC-Bench/DTC-Bench) (dtcbench)
- [FunQA](https://github.com/FunQA/FunQA) (funqa)
- [LiveXiv VQA](https://livexiv.github.io/) (livexiv_vqa)
- [LiveXiv TQA](https://livexiv.github.io/) (livexiv_tqa)
- [LSD-Bench](https://github.com/LSD-Bench/LSD-Bench) (lsdbench)
- [MIA-Bench](https://github.com/MIA-Bench/MIA-Bench) (mia_bench)
- [SNS-Bench](https://github.com/SNS-Bench/SNS-Bench) (snsbench)
- [TOMATO](https://github.com/TOMATO-Lab/TOMATO) (tomato)
- [VMC-Bench](https://github.com/VMC-Bench/VMC-Bench) (vmcbench)
- [ViVerBench](https://huggingface.co/datasets/comin/ViVerBench) (viverbench)
- [Visual Puzzles](https://github.com/VisualPuzzles/VisualPuzzles) (VisualPuzzles)
- [VisualWebBench](https://visualwebbench.github.io/) (visualwebbench)
- [V*-Bench](https://github.com/V-Bench/V-Bench) (vstar_bench)
- [WorldSense](https://worldsense.github.io/) (worldsense)
- [AV-SpeakerBench](https://plnguyen2908.github.io/AV-SpeakerBench-project-page/) (av-speakerbench)

---

## 2. Multi-image Tasks

- [CMMMU](https://cmmmu-benchmark.github.io/) (cmmmu)
  - CMMMU Validation (cmmmu_val)
  - CMMMU Test (cmmmu_test)
- [HallusionBench](https://github.com/tianyi-lab/HallusionBench) (hallusion_bench_image)
- [ICON-QA](https://iconqa.github.io/) (iconqa)
  - ICON-QA Validation (iconqa_val)
  - ICON-QA Test (iconqa_test)
- [JMMMU](https://mmmu-japanese-benchmark.github.io/JMMMU/) (jmmmu)
- [JMMMU-Pro](https://mmmu-japanese-benchmark.github.io/JMMMU_Pro/) (jmmmu_pro)
- [LLaVA-NeXT-Interleave-Bench](https://huggingface.co/datasets/lmms-lab/LLaVA-NeXT-Interleave-Bench) (llava_interleave_bench)
  - llava_interleave_bench_in_domain
  - llava_interleave_bench_out_domain
  - llava_interleave_bench_multi_view
- [MAVIS](https://github.com/seokwon99/MAVIS) (mavis_gt, mavis_multirag, mavis_textrag, mavis_imagerag and their _mini subsets)
- [MET-Bench](https://vanyacohen.com/MET-Bench/) (metbench)
  - Minecraft next-state prediction: text (metbench_minecraft_text), image (metbench_minecraft_image)
  - Chess board-state tracking: text (metbench_chess_text), image (metbench_chess_image)
  - Shell Game hidden-ball tracking: text (metbench_shell_text), image (metbench_shell_image)
- [MIRB](https://github.com/ys-zong/MIRB) (mirb)
- [MMAD](https://github.com/jam-cc/MMAD) (mmad)
- [MMLongBench](https://zhaowei-wang-nlp.github.io/MMLongBench-page/) (mmlongbench)
- [MMMU](https://mmmu-benchmark.github.io/) (mmmu)
  - MMMU Validation (mmmu_val)
  - MMMU Test (mmmu_test)
- [MMNeedle](https://mmneedle.github.io/) (`mmneedle`): single-needle localization across seven image-count/grid-size settings. [Data preparation and metrics](../../lmms_eval/tasks/mmneedle/README.md).
- [MMMU_Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) (mmmu_pro)
  - MMMU Pro (mmmu_pro)
    - MMMU Pro Original (mmmu_pro_original)
    - MMMU Pro Vision (mmmu_pro_vision)
  - MMMU Pro COT (mmmu_pro_cot)
    - MMMU Pro Original COT (mmmu_pro_original_cot)
    - MMMU Pro Vision COT (mmmu_pro_vision_cot)
- [MMT Multiple Image](https://mmt-bench.github.io/) (mmt_mi)
  - MMT Multiple Image Validation (mmt_mi_val)
  - MMT Multiple Image Test (mmt_mi_test)
- [MuirBench](https://muirbench.github.io/) (muirbench)
- [TAT-DQA](https://github.com/NExTplusplus/TAT-DQA) (tat_dqa): test gold; JSON answer/scale adaptation with Doc2SoarGraph EM/F1 and scale accuracy.
- [MP-DocVQA](https://github.com/rubenpt91/MP-DocVQA-Framework) (multidocvqa)
  - MP-DocVQA Validation (multidocvqa_val)
  - MP-DocVQA Test (multidocvqa_test)
- [OlympiadBench](https://github.com/OpenBMB/OlympiadBench) (olympiadbench)
  - OlympiadBench Test English (olympiadbench_test_en)
  - OlympiadBench Test Chinese (olympiadbench_test_cn)
- [OlympiadBench MIMO](https://github.com/OpenBMB/OlympiadBench) (olympiadbench_mimo)
- [MEGA-Bench](https://tiger-ai-lab.github.io/MEGA-Bench/) (megabench)
  - MEGA-Bench Core (megabench_core)
  - MEGA-Bench Open (megabench_open)
  - MEGA-Bench Core single-image subset (megabench_core_si)
  - MEGA-Bench Open single-image subset (megabench_open_si)

---

## 3. Video Tasks

### General Video Understanding
- [ActivityNet-QA](https://github.com/MILVLG/activitynet-qa) (activitynetqa_generation)
- [CVRR-ES](https://github.com/mbzuai-oryx/CVRR-Evaluation-Suite) (cvrr)
  - cvrr_continuity_and_object_instance_count
  - cvrr_fine_grained_action_understanding
  - cvrr_interpretation_of_social_context
  - cvrr_interpretation_of_visual_context
  - cvrr_multiple_actions_in_a_single_video
  - cvrr_non_existent_actions_with_existent_scene_depictions
  - cvrr_non_existent_actions_with_non_existent_scene_depictions
  - cvrr_partial_actions
  - cvrr_time_order_understanding
  - cvrr_understanding_emotional_context
  - cvrr_unusual_and_physically_anomalous_activities
- [CinePile](https://cinepile.github.io/) (cinepile)
- [EgoSchema](https://github.com/egoschema/EgoSchema) (egoschema)
  - egoschema_mcppl
  - egoschema_subset_mcppl
  - egoschema_subset
- [EgoLifeQA](https://egolife-ai.github.io/) (egolifeqa) - Questions about a week of egocentric video, answered from fixed 30-second clips. [Usage](../../lmms_eval/tasks/egolifeqa/README.md)
  - Clips at the annotated evidence times (egolifeqa_evidence)
  - Clip at the question time (egolifeqa_query)
- [EgoPlan](https://github.com/ChenYi99/EgoPlan) (egoplan)
- [EgoTempo](https://github.com/google-research-datasets/egotempo) (egotempo)
- [EgoThink](https://github.com/AdaCheng/EgoThink) (egothink)
- [HERBench](https://huggingface.co/datasets/DanBenAmi/HERBench) (herbench)
  - Full set, 27,631 questions / 335 videos (herbench_full)
  - Lite subset, 2,000 questions / 68 videos (herbench_lite)
  - Refined lite subset, 1,971 questions / 68 videos (herbench_lite_v2)
- [IMAVB](https://huggingface.co/datasets/ngqtrung/IMAVB) (imavb) - Audio-visual false-premise detection on movie clips; group mean = balanced accuracy. [Usage](../../lmms_eval/tasks/imavb/README.md)
  - imavb_standard_vision
  - imavb_standard_audio
  - imavb_misleading_vision
  - imavb_misleading_audio
- [IntPhys2](https://arxiv.org/abs/2506.09849) (intphys2)
  - intphys2_debug
- [MLVU](https://github.com/JUNJIE99/MLVU) (mlvu)
- [MMR-V](https://huggingface.co/datasets/JokerJan/MMR-VBench) (mmr_v)
  - Direct answer (mmr_v)
  - Chain-of-thought (mmr_v_cot)
  - Both variants (mmr_v_all)
- [MMT-Bench](https://mmt-bench.github.io/) (mmt)
  - MMT Validation (mmt_val)
  - MMT Test (mmt_test)
- [MVBench](https://github.com/OpenGVLab/Ask-Anything/blob/main/video_chat2/MVBENCH.md) (mvbench)
  - mvbench_action_sequence
  - mvbench_moving_count
  - mvbench_action_prediction
  - mvbench_episodic_reasoning
  - mvbench_action_antonym
  - mvbench_action_count
  - mvbench_scene_transition
  - mvbench_object_shuffle
  - mvbench_object_existence
  - mvbench_fine_grained_pose
  - mvbench_unexpected_action
  - mvbench_moving_direction
  - mvbench_state_change
  - mvbench_object_interaction
  - mvbench_character_order
  - mvbench_action_localization
  - mvbench_counterfactual_inference
  - mvbench_fine_grained_action
  - mvbench_moving_attribute
  - mvbench_egocentric_navigation
- [TVBench](https://huggingface.co/datasets/FunAILab/TVBench) (tvbench)
  - tvbench_action_antonym
  - tvbench_action_count
  - tvbench_action_localization
  - tvbench_action_sequence
  - tvbench_egocentric_sequence
  - tvbench_moving_direction
  - tvbench_object_count
  - tvbench_object_shuffle
  - tvbench_scene_transition
  - tvbench_unexpected_action
- [MotionBench](https://motion-bench.github.io/) (motionbench)
  - motionbench_full
- [NExT-QA](https://github.com/doc-doc/NExT-QA) (nextqa)
  - NExT-QA Multiple Choice Test (nextqa_mc_test)
  - NExT-QA Open Ended Validation (nextqa_oe_val)
  - NExT-QA Open Ended Test (nextqa_oe_test)
  - Open-ended WUPS scoring requires `pywsd`, available in the `lmms-eval[metrics]` extra. On a fresh cache, the task downloads NLTK data and `pywsd` fetches its WordNet lexicon. Multiple-choice scoring can run without `pywsd`.
- [OmniCompass](https://huggingface.co/datasets/VCLab-PolyU/OmniCompass) (omnicompass_vl, omnicompass_av) - Temporal grounding, spatial grounding and video QA with paired Text/Text+Image specifications and visual/audio-visual tracks. [Usage](../../lmms_eval/tasks/omnicompass/README.md)
- [PerceptionTest](https://github.com/google-deepmind/perception_test) (perceptiontest)
  - PerceptionTest Test
    - perceptiontest_test_mc
    - perceptiontest_test_mcppl
  - PerceptionTest Validation
    - perceptiontest_val_mc
    - perceptiontest_val_mcppl
- [PLM VideoBench](https://github.com/PLM-VideoBench/PLM-VideoBench) (plm_videobench)
- [SciVideoBench](https://scivideobench.github.io/) (scivideobench)
- [SIS-Bench](https://huggingface.co/datasets/choucsan/SIS-Bench) (sis_bench)
- [MINERVA](https://arxiv.org/abs/2505.00681) (minerva)
- [VANTAGE-Bench](https://huggingface.co/datasets/nvidia/PhysicalAI-VANTAGE-Bench) (vantage_vqa) - Physical AI video VQA
- [VCRBench](https://huggingface.co/datasets/pritamqu/VCRBench) (vcrbench) - Causal step ordering over procedural video ([code](https://github.com/pritamqu/VCRBench))
- [Video-ChatGPT](https://github.com/mbzuai-oryx/Video-ChatGPT) (videochatgpt)
  - Video-ChatGPT Generic (videochatgpt_gen)
  - Video-ChatGPT Temporal (videochatgpt_temporal)
  - Video-ChatGPT Consistency (videochatgpt_consistency)
- [Video-Index](https://huggingface.co/datasets/Video-Index/Video-Index) (video_index) - 840 multiple-choice questions from 76 video benchmarks, four capability groups, rule-based scoring
  - Video file (video_index)
  - Frames of the paper protocol (video_index_1fps, video_index_64frame, video_index_32frame, video_index_8frame)
  - Question and options only, four option permutations (video_index_blind)
- [Video-MME](https://video-mme.github.io/) (videomme)
- [Video-MMMU](https://videommmu.github.io/) (videommmu)
- [VideoEval-Pro](https://tiger-ai-lab.github.io/VideoEval-Pro/) (videoevalpro)
- [VideoMathQA](https://mbzuai-oryx.github.io/VideoMathQA) (videomathqa)
- [Vinoground](https://vinoground.github.io) (vinoground)
- [WorldQA](https://zhangyuanhan-ai.github.io/WorldQA/) (worldqa)
  - [Checking audio in a WorldQA run](../../lmms_eval/tasks/worldqa/README.md)
  - WorldQA Generation (worldqa_gen)
  - WorldQA Multiple Choice (worldqa_mc)
- [WorldVQA](https://huggingface.co/datasets/moonshotai/WorldVQA) (worldvqa)
  - WorldQA Compatibility Generation (worldvqa_gen)
  - WorldQA Compatibility Multiple Choice (worldvqa_mc)
- [YouCook2](http://youcook2.eecs.umich.edu/) (youcook2_val)

### Long Video & Temporal Understanding
- [AoTBench](https://huggingface.co/datasets/sherryxzh/AoTBench) (aotbench) - Sensitivity to temporal direction in video ([code](https://github.com/zihuixue/seeAoT))
  - Reversed segment detection (aotbench_reversefilm, aotbench_ucf101)
  - Directional caption matching (aotbench_rtime_t2v, aotbench_rtime_v2t)
  - Temporally demanding video QA (aotbench_qa)
- [Charades-STA](https://github.com/jiyanggao/TALL) (charades_sta)
- [CG-Bench](https://github.com/CG-Bench/CG-Bench) (cgbench)
  - Video-only MCQ (cgbench)
  - Video plus frame-aligned subtitles (cgbench_subtitles)
  - Both variants (cgbench_all)
- [CG-AV-Counting](https://av-reasoner.github.io/) (cgav_counting)
  - Full-video counting (cgav_counting_long): ACC, OBOA, MAE, RMSE
  - Reference-clip counting (cgav_counting_ref): ACC, OBOA, MAE, RMSE
  - White-box event/object/attribute clue grounding (cgav_counting_clue): WCS, IFA
- [FALCON-Bench](https://falcon-bench.github.io/) (FALCONBench) - One-hour-long video understanding
- [LEMONADE](https://huggingface.co/datasets/amathislab/LEMONADE) (lemonade)
- [LongTimescope](https://longtimescope.github.io/) (longtimescope)
- [LongVT](https://longvt-bench.github.io/) (longvt) - Tool-based long video understanding
- [LongVideo-Reason](https://huggingface.co/datasets/LongVideo-Reason/longvideo-reason) (longvideo_reason) - Long-video reasoning over temporal, goal, spatial and plot perspectives ([code](https://github.com/NVlabs/Long-RL))
- [LongVideoBench](https://github.com/longvideobench/LongVideoBench) (longvideobench)
- [NEPTUNE](https://github.com/google-deepmind/neptune) (neptune)
  - Video-path subsets: neptune_full_v, neptune_mma_v, neptune_mmh_v
  - Frame-sampled subsets: neptune_full_i, neptune_mma_i, neptune_mmh_i
  - Example: `python -m lmms_eval --model qwen2_5_vl --tasks neptune_full_v --limit 5 --batch_size 1`
- [MovieChat](https://github.com/rese1f/MovieChat) (moviechat)
  - Global Mode for entire video (moviechat_global)
  - Breakpoint Mode for specific moments (moviechat_breakpoint)
- [TempCompass](https://github.com/llyx97/TempCompass) (tempcompass)
  - tempcompass_multi_choice
  - tempcompass_yes_no
  - tempcompass_caption_matching
  - tempcompass_captioning
- [TempCore](https://arxiv.org/abs/2509.01167) (tempcore) - Temporally sensitive subsets of six video QA benchmarks ([data](https://huggingface.co/datasets/HJOK/TempCore), [usage](../../lmms_eval/tasks/tempcore/README.md))
  - tempcore_mvbench, tempcore_nextqa, tempcore_egoschema, tempcore_mlvu, tempcore_longvideobench, tempcore_videomme
- [TemporalBench](https://huggingface.co/datasets/microsoft/TemporalBench) (temporalbench)
  - temporalbench_short_qa
  - temporalbench_long_qa
  - temporalbench_short_caption
- [Timescope](https://github.com/Timescope/Timescope) (timescope)
- [VRBench](https://huggingface.co/datasets/OpenGVLab/VRBench) (vrbench) - Multi-step reasoning over long narrative video ([code](https://github.com/OpenGVLab/VRBench))
  - Multiple-choice outcome QA (vrbench_mcq)
  - LLM-judged reasoning process (vrbench_process)
  - Both variants (vrbench)

### Video Captioning & Description
- [Vatex](https://eric-xw.github.io/vatex-website/index.html) (vatex)
  - Vatex Chinese (vatex_val_zh)
  - Vatex Test (vatex_test)
- [VDC](https://github.com/rese1f/aurora) (vdc)
  - VDC Detailed Caption (detailed_test)
  - VDC Camera Caption (camera_test)
  - VDC Short Caption (short_test)
  - VDC Background Caption (background_test)
  - VDC Main Object Caption (main_object_test)
- [VideoDetailDescription](https://huggingface.co/datasets/lmms-lab/VideoDetailCaption) (video_dc499)
- [Video-TT](https://github.com/Video-TT/Video-TT) (video-tt)
- [VITATECS](https://github.com/lscpku/VITATECS) (vitatecs)
  - VITATECS Direction (vitatecs_direction)
  - VITATECS Intensity (vitatecs_intensity)
  - VITATECS Sequence (vitatecs_sequence)
  - VITATECS Compositionality (vitatecs_compositionality)
  - VITATECS Localization (vitatecs_localization)
  - VITATECS Type (vitatecs_type)

---

## 4. Audio & Speech Tasks

### Speech Recognition
- [Common Voice 15](https://commonvoice.mozilla.org/) (common_voice_15)
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (fleurs)
- [GigaSpeech](https://github.com/SpeechColab/GigaSpeech) (gigaspeech)
- [LibriSpeech](https://www.openslr.org/12) (librispeech)
- [Open ASR](https://huggingface.co/datasets/esb/datasets) (open_asr)
- [People Speech](https://mlcommons.org/en/peoples-speech/) (people_speech)
- [TEDLium](https://www.openslr.org/51/) (tedlium)
- [WenetSpeech](https://wenet.org.cn/WenetSpeech/) (wenet_speech)
- [XLRS](https://huggingface.co/datasets/facebook/multilingual_librispeech) (xlrs)

### Speech Translation
- [CoVoST2](https://github.com/facebookresearch/covost) (covost2)

### Audio Understanding & QA
- [AIR-Bench](https://github.com/OFA-Sys/AIR-Bench) (air_bench)
  - air_bench_chat (chat-based audio understanding)
  - air_bench_foundation (foundation audio tasks)
- [Alpaca Audio](https://huggingface.co/datasets/alpaca-audio) (alpaca_audio)
- [AV-Odyssey](https://github.com/AV-Odyssey/AV-Odyssey) (av_odyssey)
- [Clotho-AQA](https://zenodo.org/record/6473207) (clotho_aqa)
- [MuchoMusic](https://huggingface.co/datasets/MuchoMusic/MuchoMusic) (muchomusic)
- [MMAU](https://github.com/MMAU-Bench/MMAU) (mmau)
- [Step2 Audio Paralinguistic](https://github.com/Step2-Audio/Step2-Audio) (step2_audio_paralinguistic)
- [VocalSound](https://github.com/YuanGongND/vocalsound) (vocalsound)
- [VoiceBench](https://voicebench.github.io/) (voicebench)
- [WavCaps](https://github.com/XinhaoMei/WavCaps) (wavcaps)

### Full-Duplex / Streaming Interaction
- [Full-Duplex-Bench v1.5](https://github.com/DanielLin94144/Full-Duplex-Bench) (full_duplex_bench)
  - fdb_user_interruption, fdb_user_backchannel, fdb_talking_to_other, fdb_background_speech
- [Omni-DuplexEval](https://github.com/OpenBMB/Omni-DuplexEval) (omni_duplexeval)
  - omni_duplexeval_rtd (6 real-time-description configs)
  - omni_duplexeval_pr (event reminder, post-event reminder, correction)
- [OmniLiveAct](https://github.com/OpenBMB/OmniLiveAct) (omniliveact)
  - 100 streaming tasks / 194 actions; visual, audio, and audio-visual tool triggers

---

## 5. Document Understanding Tasks

- [CC-OCR V2](https://github.com/Eioss/CC-OCR-V2) (cc_ocr_v2)
- [DocAtlas-Bench](https://github.com/ahmedheakl/DocAtlas) (docatlas_bench)
- [DOCVQA](https://github.com/anisha2102/docvqa) (docvqa)
  - DOCVQA Validation (docvqa_val)
  - DOCVQA Test (docvqa_test)
- [DocVQA 2026](https://github.com/VLR-CVC/DocVQA2026) (docvqa_2026)
- [DUDE](https://arxiv.org/abs/2305.08455) (dude)
- [FERMAT-PINK](https://github.com/9115jin/PINK) (fermat_pink) - Over-correction-aware OCR of handwritten multi-line math solutions
- [ExtractBench](https://github.com/run-llama/ExtractBench) (extractbench): schema-guided extraction; full-document single-turn adaptation with official Value F1.
  - Short (extractbench_short), medium (extractbench_medium), long (extractbench_long)
- [MMLongBench-Doc](https://mayubo2333.github.io/MMLongBench-Doc/) (mmlongbench_doc)
- [GEdit-Bench](https://github.com/GEdit-Bench/GEdit-Bench) (gedit_bench)
- [Infographic VQA](https://www.docvqa.org/datasets/infographicvqa) (infovqa)
  - Infographic VQA Validation (infovqa_val)
  - Infographic VQA Test (infovqa_test)
- [OfficeQA](https://github.com/databricks/officeqa) (officeqa)
- [OfficeQA Pro V2](https://huggingface.co/datasets/databricks/officeqa-pro-v2) (officeqa_pro_v2) - Full-corpus grounded financial reasoning; gated dataset (accept the terms on Hugging Face, CC BY-SA 4.0) that needs a corpus-enabled agent ([usage](../../lmms_eval/tasks/officeqa_pro_v2/README.md))
- [OCRBench](https://github.com/Yuliang-Liu/MultimodalOCR) (ocrbench)
- [OCRBench v2](https://github.com/Yuliang-Liu/MultimodalOCR) (ocrbench_v2)
- [olmOCR-Bench](https://github.com/allenai/olmocr/tree/main/olmocr/bench) (olmocr_bench)
- [OmniDocBench](https://github.com/opendatalab/OmniDocBench) (omnidocbench)
- [PRISMM-Bench](https://arxiv.org/abs/2510.16505) (prismm_bench)
  - PRISMM-Bench Identification (prismm_bench_identification)
  - PRISMM-Bench Identification Whole Page Context (prismm_bench_identification_whole_page)
  - PRISMM-Bench Identification Whole Document Context (prismm_bench_identification_whole_doc)
  - PRISMM-Bench Remedy (prismm_bench_remedy)
  - PRISMM-Bench Remedy Whole Page Context (prismm_bench_remedy_whole_page)
  - PRISMM-Bench Remedy Whole Document Context(prismm_bench_remedy_whole_doc)
  - PRISMM-Bench Pair Match (prismm_bench_pair_match)
- [ScreenSpot](https://github.com/njucckevin/SeeClick) (screenspot)
  - ScreenSpot REC / Grounding (screenspot_rec)
  - ScreenSpot REG / Instruction Generation (screenspot_reg)
- [ST-VQA](https://rrc.cvc.uab.es/?ch=11) (stvqa)
- [SynthDog](https://github.com/clovaai/donut) (synthdog)
  - SynthDog English (synthdog_en)
  - SynthDog Chinese (synthdog_zh)
- [TABVERSE](https://github.com/mbzuai-nlp/TABVERSE) (tabverse)
  - Cross-format question answering (tabverse_qa)
  - Structural understanding (tabverse_suc)
  - Image-to-markup reconstruction (tabverse_sr)
- [TextCaps](https://textvqa.org/textcaps/) (textcaps)
  - TextCaps Validation (textcaps_val)
  - TextCaps Test (textcaps_test)
- [TextVQA](https://textvqa.org/) (textvqa)
  - TextVQA Validation (textvqa_val)
  - TextVQA Test (textvqa_test)
- [WebSRC](https://x-lance.github.io/WebSRC/) (websrc)
  - WebSRC Validation (websrc_val)
  - WebSRC Test (websrc_test)

---

## 6. Mathematical Reasoning Tasks

- [AIME](https://artofproblemsolving.com/wiki/index.php/AIME_Problems_and_Solutions) (aime)
- [DynaMath](https://dynamath.github.io/) (dynamath)
- [GSM8K](https://github.com/openai/grade-school-math) (gsm8k)
- [MathCanvas](https://huggingface.co/datasets/shiwk24/MathCanvas-Bench) (mathcanvas)
  - MathCanvas Algebra (mathcanvas_algebra)
  - MathCanvas Analytic Geometry (mathcanvas_analytic_geometry)
  - MathCanvas Calculus and Vector (mathcanvas_calculus_and_vector)
  - MathCanvas Plane Geometry (mathcanvas_plane_geometry)
  - MathCanvas Solid Geometry (mathcanvas_solid_geometry)
  - MathCanvas Statistics (mathcanvas_statistics)
  - MathCanvas Transformational Geometry (mathcanvas_transformational_geometry)
  - MathCanvas Trigonometry (mathcanvas_trigonometry)
- [MathKangaroo](https://huggingface.co/datasets/dfkiuser/kangaroo_math_mc_questions) (mathkangaroo)
- [MathVerse](https://github.com/ZrrSkywalker/MathVerse) (mathverse)
  - MathVerse Text Dominant (mathverse_testmini_text_dominant)
  - MathVerse Text Only (mathverse_testmini_text_only)
  - MathVerse Text Lite (mathverse_testmini_text_lite)
  - MathVerse Vision Dominant (mathverse_testmini_vision_dominant)
  - MathVerse Vision Intensive (mathverse_testmini_vision_intensive)
  - MathVerse Vision Only (mathverse_testmini_vision_only)
- [MathVision](https://huggingface.co/datasets/MathLLMs/MathVision) (mathvision)
  - MathVision TestMini (mathvision_testmini)
  - MathVision Test (mathvision_test)
  - MathVision Relaxed TestMini (mathvision_relaxed_testmini)
  - MathVision Relaxed Test (mathvision_relaxed_test)
  - MathVision Reason TestMini (mathvision_reason_testmini)
  - MathVision Reason Test (mathvision_reason_test)
- [MathVista](https://mathvista.github.io/) (mathvista)
  - MathVista Validation (mathvista_testmini)
  - MathVista Test (mathvista_test)
- [OpenAI Math](https://github.com/openai/prm800k) (openai_math)
- [SciBench](https://github.com/mandyyyyii/scibench) (scibench)
- [WeMath](https://wemath.github.io/) (wemath)

---

## 7. Spatial & Grounding Tasks

### Referring Expression Comprehension
- [Ferret](https://github.com/apple/ml-ferret) (ferret)
- [HumanRef](https://huggingface.co/datasets/IDEA-Research/HumanRef) (humanref)
- [OSWorld-Verified (OSWorld-G)](https://xlang.ai/blog/osworld-verified) (osworld_g)
- [RefCOCO](https://github.com/lichengunc/refer) (refcoco)
  - refcoco_seg_test, refcoco_seg_val
  - refcoco_seg_testA, refcoco_seg_testB
  - refcoco_bbox_test, refcoco_bbox_val
  - refcoco_bbox_testA, refcoco_bbox_testB
- [RefCOCO+](https://github.com/lichengunc/refer) (refcoco+)
  - refcoco+_seg_val, refcoco+_seg_testA, refcoco+_seg_testB
  - refcoco+_bbox_val, refcoco+_bbox_testA, refcoco+_bbox_testB
- [RefCOCOg](https://github.com/lichengunc/refer) (refcocog)
  - refcocog_seg_test, refcocog_seg_val
  - refcocog_bbox_test, refcocog_bbox_val
- [RefSpatial](https://refspatial.github.io/) (refspatial)

### Spatial Reasoning
- [CS-Bench](https://csbench.github.io/) (csbench)
- [EmbSpatial](https://github.com/EmbSpatial/EmbSpatial) (embspatial)
- [ERQA](https://github.com/ERQA-Bench/ERQA) (erqa)
- [OmniSpatial](https://omnispatial.github.io/) (omnispatial)
- [Point-Bench](https://pointarena.github.io/) (pointbench)
- [Where2Place](https://where2place.github.io/) (where2place)
- [RoboAfford-Eval](https://huggingface.co/datasets/tyb197/RoboAfford-Eval) (roboafford)
- [ShareRobot-Bench](https://huggingface.co/datasets/BAAI/ShareRobot-Bench) (`share_robot`: `share_robot_affordance`, `share_robot_trajectory`)
- [MultihopSpatial](https://huggingface.co/datasets/etri-vilab/MultihopSpatial) (multihopspatial)
- [Spatial Scene Bench](https://github.com/selfishout/spatial-scene-bench) (spatial_scene_bench)
- [SPaRC](https://sparc.gipplab.org/) (sparc_visual)
  - SPaRC Hard, level 5 only (sparc_visual_hard)

---

## 8. Text-only Language Tasks

- [ARC](https://allenai.org/data/arc) (arc)
- [GPQA](https://github.com/idavidrein/gpqa) (gpqa)
- [GSM8K](https://github.com/openai/grade-school-math) (gsm8k)
- [HellaSwag](https://rowanzellers.com/hellaswag/) (hellaswag)
- [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) (ifeval)
- [K12](https://github.com/K12-Benchmark/K12) (k12)
- [LogicVista](https://github.com/LogicVista/LogicVista) (logicvista)
- [MedQA](https://github.com/jind11/MedQA) (medqa)
- [MMLU](https://github.com/hendrycks/test) (mmlu)
- [MMLU_Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro) (mmlu_pro)
- [OpenHermes](https://huggingface.co/datasets/teknium/OpenHermes-2.5) (openhermes)
- [Super GPQA](https://github.com/SuperGPQA/SuperGPQA) (super_gpqa)

---

## 9. Multimodal Evaluation & Meta-benchmarks

- [Capability](https://github.com/Capability-Bench/Capability) (capability)
- [EMMA](https://github.com/EMMA-Bench/EMMA) (emma)
- [MindCube](https://mindcube.github.io/) (mindcube)
- [Mix Evals](https://github.com/mix-evals/mix-evals) (mix_evals)
- [Multi-Crit](https://github.com/tyxiong23/Multi-Crit) (multi_crit)
  - Multi-Crit Open-ended (multi_crit_open_ended)
  - Multi-Crit Reasoning (multi_crit_reasoning)
- [Multimodal RewardBench](https://huggingface.co/datasets/allenai/reward-bench) (multimodal_rewardbench)
- [Omni-Bench](https://omni-bench.github.io/) (omni_bench)
- [PhyX](https://phyx-bench.github.io/) (phyx) - Physics grounded reasoning
- [UEval](https://github.com/UEval/UEval) (ueval)
- [VL-RewardBench](https://vl-rewardbench.github.io) (vl_rewardbench)

---

## 10. Supported Models

### Chat Template Models (Recommended)
| Model Name | Class | Description |
|------------|-------|-------------|
| `qwen2_5_vl` | Qwen2_5_VL | Qwen2.5-VL vision-language model |
| `qwen3_vl` | Qwen3_VL | Qwen3-VL vision-language model |
| `llava_hf` | LlavaHf | LLaVA via Hugging Face |
| `llava_onevision1_5` | Llava_OneVision1_5 | LLaVA-OneVision 1.5 |
| `thyme` | Thyme | Thyme multimodal model |
| `longvila` | LongVila | Long video understanding model |
| `bagel_lmms_engine` | BagelLmmsEngine | Bagel LMMS engine |
| `vllm` | VLLM | vLLM backend |
| `vllm_generate` | VLLMGenerate | vLLM generation mode |
| `sglang` | Sglang | SGLang serving backend |
| `sglang_diffusion` | SGLangDiffusion | SGLang image/video diffusion backend (including Wan) |
| `huggingface` | Huggingface | Generic HuggingFace models |
| `openai` | OpenAICompatible | OpenAI-compatible APIs (aliases: `openai_compatible`, `openai_compatible_chat`) |
| `async_openai` | AsyncOpenAIChat | Async OpenAI chat (alias: `async_openai_compatible_chat`) |

### Simple/Legacy Models
| Model Name | Class | Modality |
|------------|-------|----------|
| `aero` | Aero | Image, Audio |
| `aria` | Aria | Image, Video |
| `auroracap` | AuroraCap | Image, Video captioning |
| `bagel` | Bagel | Image |
| `batch_gpt4` | BatchGPT4 | API |
| `claude` | Claude | Image, Video |
| `cogvlm2` | CogVLM2 | Image |
| `egogpt` | EgoGPT | Video |
| `from_log` | FromLog | Utility |
| `fuyu` | Fuyu | Image |
| `gemini_api` | GeminiAPI | Image, Audio |
| `gemma3` | Gemma3 | Image |
| `gpt4o_audio` | GPT4OAudio | Audio, Vision API |
| `gpt4v` | GPT4V | Image, Video API |
| `idefics2` | Idefics2 | Image |
| `instructblip` | InstructBLIP | Image |
| `internvideo2` | InternVideo2 | Video |
| `internvideo2_5` | InternVideo2_5 | Video |
| `internvl` | InternVLChat | Image |
| `internvl2` | InternVL2 | Image |
| `llama_vid` | LLaMAVid | Video |
| `llama_vision` | LlamaVision | Image |
| `llava` | Llava | Image |
| `llava_onevision` | Llava_OneVision | Image, Video |
| `llava_onevision_moviechat` | Llava_OneVision_MovieChat | Long Video |
| `llava_sglang` | LlavaSglang | Image (vLLM) |
| `llava_vid` | LlavaVid | Video |
| `longva` | LongVA | Long Video |
| `mantis` | Mantis | Multi-image |
| `minicpm_o_45` | MiniCPM_O_45 | Omni (image/audio/video, half-duplex) |
| `minicpm_o_45_duplex` | MiniCPM_O_45Duplex | Omni (full-duplex streaming) |
| `minicpm_o_55_duplex` | MiniCPM_O_55Duplex | Omni (full-duplex streaming tool use; alias `minicpm_o_55`) |
| `minicpm_v` | MiniCPM_V | Image |
| `minimonkey` | MiniMonkey | Image |
| `moviechat` | MovieChat | Long Video |
| `mplug_owl_video` | mplug_Owl | Video |
| `ola` | Ola | Multimodal |
| `oryx` | Oryx | Multimodal |
| `phi3v` | Phi3v | Image |
| `phi4_multimodal` | Phi4 | Multimodal |
| `plm` | PerceptionLM | Image |
| `qwen_vl` | Qwen_VL | Image |
| `qwen_vl_api` | Qwen_VL_API | API |
| `qwen2_5_omni` | Qwen2_5_Omni | Image, Video, Audio |
| `qwen2_audio` | Qwen2_Audio | Audio |
| `qwen2_vl` | Qwen2_VL | Image, Video |
| `reka` | Reka | Multimodal API |
| `ross` | Ross | Multimodal |
| `slime` | Slime | Multimodal |
| `srt_api` | SRT_API | API |
| `tinyllava` | TinyLlava | Image |
| `videoChatGPT` | VideoChatGPT | Video |
| `video_llava` | VideoLLaVA | Video |
| `videochat2` | VideoChat2 | Video |
| `videochat_flash` | VideoChat_Flash | Video |
| `videollama3` | VideoLLaMA3 | Video |
| `vila` | VILA | Image, Video |
| `vita` | VITA | Multimodal |
| `vora` | VoRA | Multimodal |
| `vqtoken` | VQToken | Learned VQ-Attention on LLaVA-OneVision (Image, Video) |
| `whisper` | Whisper | Audio |
| `whisper_vllm` | WhisperVllm | Audio |
| `xcomposer2_4KHD` | XComposer2_4KHD | High-resolution Image |
| `xcomposer2d5` | XComposer2D5 | Image |

---

## Modality Support Summary

| Modality | Model Count |
|----------|-------------|
| Image | 50+ |
| Video | 20+ |
| Audio | 5+ |
| Multimodal (2+ modalities) | 15+ |
| API-based | 8+ |
| **Total Unique Models** | **70+** |
