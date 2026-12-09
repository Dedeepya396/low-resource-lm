# Attention Analysis (post-finetune)

## Model H (Telugu)

**Prompt `H_te-test-005908`:** ప్రియ వయస్సు 56 సంవత్సరాలు, విజయ్ వయస్సు 7 సంవత్సరాలు. వీరిద్దరిలో ఎవరికి వయస్సు ఎక్కువ?

- Layer 0 (early): local-attention fraction 0.793 → 0.797 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005908_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005908_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.513 → 0.473 (more long-range). Most-specialized head 1 (pretrained) → 3 (finetuned); most-diffuse head 4 → 5.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005908_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005908_layer7_avg.png`

**Prompt `H_te-test-005590`:** మంజుల ధర 3185 రూపాయలు, ప్రియ ధర 1166 రూపాయలు. వీరిద్దరిలో ఎవరికి ధర తక్కువ?

- Layer 0 (early): local-attention fraction 0.773 → 0.777 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005590_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005590_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.426 → 0.423 (roughly unchanged). Most-specialized head 3 (pretrained) → 3 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005590_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005590_layer7_avg.png`

**Prompt `H_te-test-005546`:** మంజుల ధర 4259 రూపాయలు, శ్రీదేవి ధర 825 రూపాయలు. వీరిద్దరిలో ఎవరికి ధర తక్కువ?

- Layer 0 (early): local-attention fraction 0.766 → 0.769 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005546_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005546_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.426 → 0.426 (roughly unchanged). Most-specialized head 3 (pretrained) → 2 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005546_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005546_layer7_avg.png`

**Prompt `H_te-test-005984`:** శ్రీదేవి దూరం 502 కి.మీ., వసంత దూరం 127 కి.మీ.. వీరిద్దరిలో ఎవరికి దూరం ఎక్కువ?

- Layer 0 (early): local-attention fraction 0.745 → 0.746 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005984_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005984_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.373 → 0.363 (roughly unchanged). Most-specialized head 3 (pretrained) → 3 (finetuned); most-diffuse head 6 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005984_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005984_layer7_avg.png`

**Prompt `H_te-test-005685`:** విజయ్ వయస్సు 59 సంవత్సరాలు, శ్రీదేవి వయస్సు 28 సంవత్సరాలు. వీరిద్దరిలో ఎవరికి వయస్సు ఎక్కువ?

- Layer 0 (early): local-attention fraction 0.783 → 0.786 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005685_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005685_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.468 → 0.426 (more long-range). Most-specialized head 1 (pretrained) → 1 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005685_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005685_layer7_avg.png`

**Prompt `H_te-test-005713`:** ప్రియ ధర 3205 రూపాయలు, విజయ్ ధర 3833 రూపాయలు, మంజుల ధర 4822 రూపాయలు. ముగ్గురిలో అందరికంటే ఎక్కువ ధర ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.740 → 0.738 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005713_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005713_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.318 → 0.315 (roughly unchanged). Most-specialized head 0 (pretrained) → 1 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005713_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005713_layer7_avg.png`

**Prompt `H_te-test-005695`:** రామకృష్ణ వయస్సు 60 సంవత్సరాలు, శ్రీదేవి వయస్సు 11 సంవత్సరాలు, వసంత వయస్సు 6 సంవత్సరాలు. ముగ్గురిలో అందరికంటే ఎక్కువ వయస్సు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.746 → 0.747 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005695_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005695_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.385 → 0.345 (more long-range). Most-specialized head 3 (pretrained) → 1 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005695_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005695_layer7_avg.png`

**Prompt `H_te-test-005619`:** రామకృష్ణకి 4252 రూపాయలు, ప్రియకి 2602 రూపాయలు, మంజులకి 1290 రూపాయలు ధర ఉంది. ఈ ముగ్గురిలో మధ్యస్థంగా ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.744 → 0.744 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005619_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005619_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.309 → 0.299 (roughly unchanged). Most-specialized head 1 (pretrained) → 1 (finetuned); most-diffuse head 2 → 6.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005619_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005619_layer7_avg.png`

**Prompt `H_te-test-005599`:** వసంతకి 4539 రూపాయలు, శ్రీదేవికి 4684 రూపాయలు, ప్రియకి 86 రూపాయలు ధర ఉంది. ఈ ముగ్గురిలో మధ్యస్థంగా ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.740 → 0.741 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005599_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005599_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.326 → 0.297 (more long-range). Most-specialized head 5 (pretrained) → 2 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005599_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005599_layer7_avg.png`

**Prompt `H_te-test-006028`:** మంజుల ధర 2433 రూపాయలు, రామకృష్ణ ధర 2724 రూపాయలు, విజయ్ ధర 4438 రూపాయలు. ముగ్గురిలో అందరికంటే ఎక్కువ ధర ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.747 → 0.747 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-006028_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-006028_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.323 → 0.319 (roughly unchanged). Most-specialized head 5 (pretrained) → 2 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-006028_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-006028_layer7_avg.png`

**Prompt `H_te-test-005928`:** వసంత కంటే శ్రీదేవి ఎత్తులో ఎక్కువ. రామకృష్ణ కంటే వసంత ఎత్తులో ఎక్కువ. అయితే శ్రీదేవి, వసంత, రామకృష్ణ ముగ్గురిలో అందరికంటే ఎక్కువ ఎత్తు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.715 → 0.716 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005928_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005928_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.335 → 0.360 (more local). Most-specialized head 3 (pretrained) → 3 (finetuned); most-diffuse head 2 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005928_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005928_layer7_avg.png`

**Prompt `H_te-test-005773`:** విజయ్ కంటే వసంత ఎత్తులో ఎక్కువ. శ్రీదేవి కంటే విజయ్ ఎత్తులో ఎక్కువ. అయితే వసంత, విజయ్, శ్రీదేవి ముగ్గురిలో అందరికంటే ఎక్కువ ఎత్తు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.718 → 0.720 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005773_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005773_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.313 → 0.354 (more local). Most-specialized head 1 (pretrained) → 3 (finetuned); most-diffuse head 6 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005773_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005773_layer7_avg.png`

**Prompt `H_te-test-005540`:** ప్రియ కంటే విజయ్ ఎత్తులో ఎక్కువ. మంజుల కంటే ప్రియ ఎత్తులో ఎక్కువ. అయితే విజయ్, ప్రియ, మంజుల ముగ్గురిలో అందరికంటే ఎక్కువ ఎత్తు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.721 → 0.723 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005540_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005540_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.317 → 0.363 (more local). Most-specialized head 1 (pretrained) → 1 (finetuned); most-diffuse head 6 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005540_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005540_layer7_avg.png`

**Prompt `H_te-test-005803`:** రామకృష్ణ కంటే ప్రియ ఎత్తులో ఎక్కువ. మంజుల కంటే రామకృష్ణ ఎత్తులో ఎక్కువ. అయితే ప్రియ, రామకృష్ణ, మంజుల ముగ్గురిలో అందరికంటే ఎక్కువ ఎత్తు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.726 → 0.729 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005803_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005803_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.323 → 0.361 (more local). Most-specialized head 1 (pretrained) → 3 (finetuned); most-diffuse head 6 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005803_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005803_layer7_avg.png`

**Prompt `H_te-test-005711`:** శ్రీదేవి కంటే విజయ్ ఎత్తులో ఎక్కువ. రామకృష్ణ కంటే శ్రీదేవి ఎత్తులో ఎక్కువ. అయితే విజయ్, శ్రీదేవి, రామకృష్ణ ముగ్గురిలో అందరికంటే ఎక్కువ ఎత్తు ఉన్నవారు ఎవరు?

- Layer 0 (early): local-attention fraction 0.723 → 0.726 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005711_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005711_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.327 → 0.365 (more local). Most-specialized head 1 (pretrained) → 1 (finetuned); most-diffuse head 2 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005711_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005711_layer7_avg.png`

**Prompt `H_te-test-005578`:** ప్రియ ధర 4110 రూపాయలు, శ్రీదేవి ధర 4110 రూపాయలు. ప్రియ, శ్రీదేవి కంటే ధరలో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.

- Layer 0 (early): local-attention fraction 0.730 → 0.731 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005578_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005578_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.342 → 0.401 (more local). Most-specialized head 0 (pretrained) → 0 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005578_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005578_layer7_avg.png`

**Prompt `H_te-test-005574`:** రామకృష్ణ ధర 4265 రూపాయలు, మంజుల ధర 1529 రూపాయలు. రామకృష్ణ, మంజుల కంటే ధరలో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.

- Layer 0 (early): local-attention fraction 0.738 → 0.738 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005574_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005574_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.314 → 0.373 (more local). Most-specialized head 0 (pretrained) → 1 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005574_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005574_layer7_avg.png`

**Prompt `H_te-test-005597`:** విజయ్ ధర 1944 రూపాయలు, మంజుల ధర 3735 రూపాయలు. విజయ్, మంజుల కంటే ధరలో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.

- Layer 0 (early): local-attention fraction 0.735 → 0.735 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005597_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005597_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.318 → 0.374 (more local). Most-specialized head 0 (pretrained) → 0 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005597_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005597_layer7_avg.png`

**Prompt `H_te-test-005697`:** విజయ్ ధర 2940 రూపాయలు, మంజుల ధర 1171 రూపాయలు. విజయ్, మంజుల కంటే ధరలో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.

- Layer 0 (early): local-attention fraction 0.740 → 0.739 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005697_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005697_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.320 → 0.378 (more local). Most-specialized head 0 (pretrained) → 0 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005697_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005697_layer7_avg.png`

**Prompt `H_te-test-005700`:** ప్రియ ధర 1326 రూపాయలు, శ్రీదేవి ధర 4315 రూపాయలు. ప్రియ, శ్రీదేవి కంటే ధరలో ఎక్కువగా ఉన్నారా? అవును/కాదు చెప్పండి.

- Layer 0 (early): local-attention fraction 0.732 → 0.733 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005700_layer0_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005700_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.343 → 0.404 (more local). Most-specialized head 0 (pretrained) → 0 (finetuned); most-diffuse head 4 → 4.
  - heatmaps: `outputs/attention_analysis/H_pretrained_H_te-test-005700_layer7_avg.png` vs `outputs/attention_analysis/H_finetuned_H_te-test-005700_layer7_avg.png`

## Model L (Nepali)

**Prompt `L_ne-test-005873`:** पार्वती भन्दा पदम को उचाइ बढी छ। कल्पना भन्दा पार्वती को उचाइ बढी छ। पदम र कल्पना मध्ये कसको उचाइ बढी छ?

- Layer 0 (early): local-attention fraction 0.768 → 0.766 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005873_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005873_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.313 → 0.308 (roughly unchanged). Most-specialized head 4 (pretrained) → 2 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005873_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005873_layer7_avg.png`

**Prompt `L_ne-test-005935`:** पार्वती भन्दा रमेश को उचाइ बढी छ। पदम भन्दा पार्वती को उचाइ बढी छ। रमेश र पदम मध्ये कसको उचाइ बढी छ?

- Layer 0 (early): local-attention fraction 0.768 → 0.770 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005935_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005935_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.337 → 0.348 (roughly unchanged). Most-specialized head 4 (pretrained) → 2 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005935_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005935_layer7_avg.png`

**Prompt `L_ne-test-005534`:** शोभा भन्दा पदम को दूरी बढी छ। कल्पना भन्दा शोभा को दूरी बढी छ। पदम र कल्पना मध्ये कसको दूरी बढी छ?

- Layer 0 (early): local-attention fraction 0.748 → 0.749 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005534_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005534_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.311 → 0.299 (roughly unchanged). Most-specialized head 4 (pretrained) → 4 (finetuned); most-diffuse head 5 → 3.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005534_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005534_layer7_avg.png`

**Prompt `L_ne-test-005903`:** पार्वती भन्दा यादव को उचाइ बढी छ। शोभा भन्दा पार्वती को उचाइ बढी छ। यादव र शोभा मध्ये कसको उचाइ बढी छ?

- Layer 0 (early): local-attention fraction 0.766 → 0.767 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005903_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005903_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.324 → 0.326 (roughly unchanged). Most-specialized head 0 (pretrained) → 2 (finetuned); most-diffuse head 3 → 3.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005903_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005903_layer7_avg.png`

**Prompt `L_ne-test-005653`:** पदम भन्दा शोभा को उचाइ बढी छ। रमेश भन्दा पदम को उचाइ बढी छ। शोभा र रमेश मध्ये कसको उचाइ बढी छ?

- Layer 0 (early): local-attention fraction 0.752 → 0.754 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005653_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005653_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.350 → 0.369 (roughly unchanged). Most-specialized head 4 (pretrained) → 2 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005653_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005653_layer7_avg.png`

**Prompt `L_ne-test-005936`:** पदम को उचाइ 198 सेन्टिमिटर छ, कल्पना को उचाइ 192 सेन्टिमिटर छ। के पदम र कल्पना दुवैको उचाइ बराबर छ? हो/होइन भन्नुहोस्।

- Layer 0 (early): local-attention fraction 0.760 → 0.758 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005936_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005936_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.279 → 0.259 (roughly unchanged). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005936_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005936_layer7_avg.png`

**Prompt `L_ne-test-005906`:** शोभा को उचाइ 164 सेन्टिमिटर छ, पार्वती को उचाइ 172 सेन्टिमिटर छ। के शोभा र पार्वती दुवैको उचाइ बराबर छ? हो/होइन भन्नुहोस्।

- Layer 0 (early): local-attention fraction 0.753 → 0.752 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005906_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005906_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.261 → 0.255 (roughly unchanged). Most-specialized head 1 (pretrained) → 2 (finetuned); most-diffuse head 5 → 3.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005906_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005906_layer7_avg.png`

**Prompt `L_ne-test-005929`:** यादव को उचाइ 197 सेन्टिमिटर छ, कल्पना को उचाइ 191 सेन्टिमिटर छ। के यादव र कल्पना दुवैको उचाइ बराबर छ? हो/होइन भन्नुहोस्।

- Layer 0 (early): local-attention fraction 0.768 → 0.767 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005929_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005929_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.276 → 0.259 (roughly unchanged). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 4 → 2.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005929_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005929_layer7_avg.png`

**Prompt `L_ne-test-005834`:** पदम को मूल्य 1763 रुपैयाँ छ, शोभा को मूल्य 2895 रुपैयाँ छ। के पदम र शोभा दुवैको मूल्य बराबर छ? हो/होइन भन्नुहोस्।

- Layer 0 (early): local-attention fraction 0.754 → 0.753 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005834_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005834_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.310 → 0.280 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005834_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005834_layer7_avg.png`

**Prompt `L_ne-test-005755`:** कल्पना को उचाइ 136 सेन्टिमिटर छ, रमेश को उचाइ 195 सेन्टिमिटर छ। के कल्पना र रमेश दुवैको उचाइ बराबर छ? हो/होइन भन्नुहोस्।

- Layer 0 (early): local-attention fraction 0.762 → 0.761 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005755_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005755_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.279 → 0.279 (roughly unchanged). Most-specialized head 2 (pretrained) → 1 (finetuned); most-diffuse head 4 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005755_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005755_layer7_avg.png`

**Prompt `L_ne-test-005689`:** शोभा को मूल्य 1570 रुपैयाँ छ, रमेश को मूल्य 2710 रुपैयाँ छ। यी दुई मध्ये कसको मूल्य बढी छ?

- Layer 0 (early): local-attention fraction 0.758 → 0.759 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005689_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005689_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.361 → 0.299 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005689_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005689_layer7_avg.png`

**Prompt `L_ne-test-005891`:** पदम को मूल्य 1028 रुपैयाँ छ, यादव को मूल्य 3683 रुपैयाँ छ। यी दुई मध्ये कसको मूल्य बढी छ?

- Layer 0 (early): local-attention fraction 0.768 → 0.769 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005891_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005891_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.344 → 0.301 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005891_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005891_layer7_avg.png`

**Prompt `L_ne-test-006006`:** पदम को मूल्य 578 रुपैयाँ छ, रमेश को मूल्य 2882 रुपैयाँ छ। यी दुई मध्ये कसको मूल्य कम छ?

- Layer 0 (early): local-attention fraction 0.768 → 0.768 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-006006_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-006006_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.370 → 0.315 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-006006_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-006006_layer7_avg.png`

**Prompt `L_ne-test-005721`:** शोभा को मूल्य 4623 रुपैयाँ छ, कल्पना को मूल्य 4062 रुपैयाँ छ। यी दुई मध्ये कसको मूल्य बढी छ?

- Layer 0 (early): local-attention fraction 0.768 → 0.767 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005721_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005721_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.339 → 0.291 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005721_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005721_layer7_avg.png`

**Prompt `L_ne-test-005531`:** कल्पना को मूल्य 3011 रुपैयाँ छ, पार्वती को मूल्य 1918 रुपैयाँ छ। यी दुई मध्ये कसको मूल्य बढी छ?

- Layer 0 (early): local-attention fraction 0.773 → 0.774 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005531_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005531_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.364 → 0.320 (more long-range). Most-specialized head 2 (pretrained) → 2 (finetuned); most-diffuse head 5 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005531_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005531_layer7_avg.png`

**Prompt `L_ne-test-005959`:** कल्पना को तौल 95 किलोग्राम, पार्वती को तौल 84 किलोग्राम, पदम को तौल 47 किलोग्राम छ। तीन मध्ये सबैभन्दा बढी तौल कसको छ?

- Layer 0 (early): local-attention fraction 0.779 → 0.779 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005959_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005959_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.275 → 0.248 (more long-range). Most-specialized head 6 (pretrained) → 1 (finetuned); most-diffuse head 0 → 5.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005959_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005959_layer7_avg.png`

**Prompt `L_ne-test-005986`:** यादव लाई 764 किलोमिटर, रमेश लाई 379 किलोमिटर, पार्वती लाई 468 किलोमिटर दूरी छ। यी तीन मध्ये बीचको दूरी भएको को हो?

- Layer 0 (early): local-attention fraction 0.761 → 0.759 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005986_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005986_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.261 → 0.241 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 4 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005986_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005986_layer7_avg.png`

**Prompt `L_ne-test-005621`:** पदम लाई 252 किलोमिटर, रमेश लाई 29 किलोमिटर, पार्वती लाई 197 किलोमिटर दूरी छ। यी तीन मध्ये बीचको दूरी भएको को हो?

- Layer 0 (early): local-attention fraction 0.750 → 0.750 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005621_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005621_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.286 → 0.244 (more long-range). Most-specialized head 2 (pretrained) → 4 (finetuned); most-diffuse head 3 → 0.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005621_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005621_layer7_avg.png`

**Prompt `L_ne-test-005910`:** रमेश लाई 269 किलोमिटर, शोभा लाई 719 किलोमिटर, यादव लाई 298 किलोमिटर दूरी छ। यी तीन मध्ये बीचको दूरी भएको को हो?

- Layer 0 (early): local-attention fraction 0.746 → 0.745 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005910_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005910_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.293 → 0.263 (more long-range). Most-specialized head 0 (pretrained) → 4 (finetuned); most-diffuse head 4 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005910_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005910_layer7_avg.png`

**Prompt `L_ne-test-005777`:** कल्पना को तौल 99 किलोग्राम, रमेश को तौल 119 किलोग्राम, पदम को तौल 103 किलोग्राम छ। तीन मध्ये सबैभन्दा बढी तौल कसको छ?

- Layer 0 (early): local-attention fraction 0.770 → 0.770 (roughly unchanged). Most-specialized head 6 (pretrained) → 6 (finetuned); most-diffuse head 1 → 1.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005777_layer0_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005777_layer0_avg.png`
- Layer 7 (late): local-attention fraction 0.285 → 0.257 (more long-range). Most-specialized head 6 (pretrained) → 1 (finetuned); most-diffuse head 5 → 3.
  - heatmaps: `outputs/attention_analysis/L_pretrained_L_ne-test-005777_layer7_avg.png` vs `outputs/attention_analysis/L_finetuned_L_ne-test-005777_layer7_avg.png`

## Model H (Telugu) vs Model L (Nepali) — attention shift comparison

Compare the per-layer local-attention-fraction deltas and head-specialization changes above between the two models' sections to see whether finetuning on comparative-reasoning prompts shifted attention similarly across languages, or diverged (e.g. one model localizing more while the other stays diffuse).