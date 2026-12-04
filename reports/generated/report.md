# ЛР2. Базовый RAG на SciFact

## Прогноз
См. `reports/forecast.md` (зафиксировать до запусков).

## Эксперимент 1 — LLM-only, RAG k=3 и Oracle

| mode | n | accuracy | recall_SUPPORT | recall_CONTRADICT | recall_NOINFO | correct_citation_fraction_positive | api_errors | parse_errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llm_only_kNone | 90 | 0.3667 | 0.1667 | 0.5000 | 0.4333 |  | 0 | 14 |
| rag_k3 | 90 | 0.6778 | 0.6000 | 0.7667 | 0.6667 | 0.5000 | 0 | 0 |
| oracle_kNone | 60 | 0.8000 | 0.7000 | 0.9000 |  | 0.7500 | 0 | 0 |
| rag_k1 | 90 | 0.7333 | 0.6000 | 0.8000 | 0.8000 | 0.4833 | 0 | 0 |
| rag_k5 | 90 | 0.4222 | 0.5000 | 0.3667 | 0.4000 | 0.3167 | 0 | 0 |

Попарные переходы:
```json
{
  "llm_only_to_rag_k3": {
    "paired_n": 90,
    "fixed": 32,
    "broken": 4,
    "both_correct": 29,
    "both_wrong": 25
  },
  "rag_k3_to_k1": {
    "paired_n": 90,
    "fixed": 9,
    "broken": 4,
    "both_correct": 57,
    "both_wrong": 20
  },
  "rag_k3_to_k5": {
    "paired_n": 90,
    "fixed": 3,
    "broken": 26,
    "both_correct": 35,
    "both_wrong": 26
  }
}
```

Oracle сравнивается только на тех же положительных 60 утверждениях:
```json
{
  "llm_only_kNone": {
    "n": 60,
    "accuracy": 0.3333333333333333
  },
  "rag_k3": {
    "n": 60,
    "accuracy": 0.6833333333333333
  },
  "oracle_kNone": {
    "n": 60,
    "accuracy": 0.8
  }
}
```

## Эксперимент 2 — влияние k

Таблица `retrieval_context_by_k.csv` содержит Hit@k, Recall@k, MRR@k, долю полностью переданного rationale, среднее число документов и prompt tokens.

## Разбор ошибок

### Свидетельство не найдено в top-3

**Claim 70 (SUPPORT):** Activation of PPM1D suppresses p53 function.

**Top-3:**
- rank 1: doc_id=11903247, score=0.794145
- rank 2: doc_id=42489926, score=0.784994
- rank 3: doc_id=31624828, score=0.781183

**Переданный контекст:**

DOC 11903247 — Regulation of autophagy by cytoplasmic p53
[0] Multiple cellular stressors, including activation of the tumour suppressor p53, can stimulate autophagy.
[1] Here we show that deletion, depletion or inhibition of p53 can induce autophagy in human, mouse and nematode cells subjected to knockout, knockdown or pharmacological inhibition of p53.
[2] Enhanced autophagy improved the survival of p53-deficient cancer cells under conditions of hypoxia and nutrient depletion, allowing them to maintain high ATP levels.
[3] Inhibition of p53 led to autophagy in enucleated cells, and cytoplasmic, not nuclear, p53 was able to repress the enhanced autophagy of p53−/− cells.
[4] Many different inducers of autophagy (for example, starvation, rapamycin and toxins affecting the endoplasmic reticulum) stimulated proteasome-mediated degradation of p53 through a pathway relying on the E3 ubiquitin ligase HDM2.
[5] Inhibition of p53 degradation prevented the activation of autophagy in several cell lines, in response to several distinct stimuli.
[6] These results provide evidence of a key signalling pathway that links autophagy to the cancer-associated dysregulation of p53.
DOC 42489926 — Small-molecule antagonists of p53-MDM2 binding: research tools and potential therapeutics.
[0] p53 regulates a key pathway which protects normal tissues from tumor development that may result from diverse forms of stress.
[1] In the absence of stress, growth suppressive and proapoptotic activity of p53 is inhibited by MDM2 which binds p53 and negatively regulates its activity and stability.
[2] MDM2 antagonists could activate p53 and may offer a novel therapeutic approach to cancer.
[3] Recently, we identified the first potent and selective low molecular weight inhibitors of MDM2-p53 binding, the Nutlins.
[4] These molecules activate the p53 pathway and suppress tumor growth in vitro and in vivo.
[5] They represent valuable new tools for studying the p53 pathway and its defects in cancer.
[6] Nutlins induce p53-dependent apoptosis in human cancer cells but appear cytostatic to proliferating normal cells.
[7] Their potent activity against osteosarcoma xenografts suggests that MDM2 antagonists may have clinical utility in the treatment of tumors with wild-type p53.
DOC 31624828 — Control of signaling-mediated clearance of apoptotic cells by the tumor suppressor p53
[0] The inefficient clearance of dying cells can lead to abnormal immune responses, such as unresolved inflammation and autoimmune conditions.
[1] We show that tumor suppressor p53 controls signaling-mediated phagocytosis of apoptotic cells through its target, Death Domain1α (DD1α), which suggests that p53 promotes both the proapoptotic pathway and postapoptotic events.
[2] DD1α appears to function as an engulfment ligand or receptor that engages in homophilic intermolecular interaction at intercellular junctions of apoptotic cells and macrophages, unlike other typical scavenger receptors that recognize phosphatidylserine on the surface of dead cells.
[3] DD1α-deficient mice showed in vivo defects in clearing dying cells, which led to multiple organ damage indicative of immune dysfunction.
[4] p53-induced expression of DD1α thus prevents persistence of cell corpses and ensures efficient generation of precise immune responses.

**Сырой ответ:**
```text
{
  "label": "NOINFO",
  "doc_id": null,
  "sentences": []
}
```

**Диагностика:** mode=rag, parse_status=valid, predicted=NOINFO, correct_label=False, correct_citation=False.


### Документ найден, но rationale не целиком попало в контекст

Подходящего случая в выполненных запусках не обнаружено. Это фиксируется как результат; вместо искусственного примера случай не создаётся.


### Обоснование передано, но ответ модели неверен

**Claim 42 (CONTRADICT):** A high microerythrocyte count raises vulnerability to severe anemia in homozygous alpha (+)- thalassemia trait subjects.

**Top-3:**
- rank 1: doc_id=18174210, score=0.843935
- rank 2: doc_id=27889071, score=0.800120
- rank 3: doc_id=40913091, score=0.776537

**Переданный контекст:**

DOC 18174210 — Increased Microerythrocyte Count in Homozygous α+-Thalassaemia Contributes to Protection against Severe Malarial Anaemia
[0] BACKGROUND The heritable haemoglobinopathy alpha(+)-thalassaemia is caused by the reduced synthesis of alpha-globin chains that form part of normal adult haemoglobin (Hb).
[1] Individuals homozygous for alpha(+)-thalassaemia have microcytosis and an increased erythrocyte count.
[2] Alpha(+)-thalassaemia homozygosity confers considerable protection against severe malaria, including severe malarial anaemia (SMA) (Hb concentration < 50 g/l), but does not influence parasite count.
[3] We tested the hypothesis that the erythrocyte indices associated with alpha(+)-thalassaemia homozygosity provide a haematological benefit during acute malaria.   

[4] METHODS AND FINDINGS Data from children living on the north coast of Papua New Guinea who had participated in a case-control study of the protection afforded by alpha(+)-thalassaemia against severe malaria were reanalysed to assess the genotype-specific reduction in erythrocyte count and Hb levels associated with acute malarial disease.
[5] We observed a reduction in median erythrocyte count of approximately 1.5 x 10(12)/l in all children with acute falciparum malaria relative to values in community children (p < 0.001).
[6] We developed a simple mathematical model of the linear relationship between Hb concentration and erythrocyte count.
[7] This model predicted that children homozygous for alpha(+)-thalassaemia lose less Hb than children of normal genotype for a reduction in erythrocyte count of >1.1 x 10(12)/l as a result of the reduced mean cell Hb in homozygous alpha(+)-thalassaemia.
[8] In addition, children homozygous for alpha(+)-thalassaemia require a 10% greater reduction in erythrocyte count than children of normal genotype (p = 0.02) for Hb concentration to fall to 50 g/l, the cutoff for SMA.
[9] We estimated that the haematological profile in children homozygous for alpha(+)-thalassaemia reduces the risk of SMA during acute malaria compared to children of normal genotype (relative risk 0.52; 95% confidence interval [CI] 0.24-1.12, p = 0.09).   

[10] CONCLUSIONS The increased erythrocyte count and microcytosis in children homozygous for alpha(+)-thalassaemia may contribute substantially to their protection against SMA.
[11] A lower concentration of Hb per erythrocyte and a larger population of erythrocytes may be a biologically advantageous strategy against the significant reduction in erythrocyte count that occurs during acute infection with the malaria parasite Plasmodium falciparum.
[12] This haematological profile may reduce the risk of anaemia by other Plasmodium species, as well as other causes of anaemia.
[13] Other host polymorphisms that induce an increased erythrocyte count and microcytosis may confer a similar advantage.
DOC 27889071 — Microcytosis, iron deficiency and thalassaemia in a multi-ethnic community: a pilot study.
[0] The high prevalence of microcytosis (defined here as mean cell haemoglobin<27 pg) with no other abnormality is a principal cause of confusion in screening for haemoglobin disorders.
[1] Here we report the results of a small pilot study aiming to resolve this confusion by routinely proceeding to plasma ferritin and HPLC assay, using the original sequestrene blood sample, when microcytosis is detected.
[2] Participants comprised a random sample of 1,302 people referred for a full blood count by their General Practitioner (GP) to the laboratory of a North London district general hospital serving a multi-ethnic inner-city population.
[3] Ethnicity was established by questionnaire.
[4] In North Europeans, microcytosis was present in 3% of males (half were iron-deficient) and 11% of females (most were iron-deficient).
[5] Among ethnic minorities, microcytosis was present in 35% of males (one tenth were iron-deficient), and 45% of females (less than half were iron-deficient): an exclusion diagnosis of "probable alpha thalassaemia" could be made in the remainder.
[6] We conclude that when microcytosis is present, routine further analysis of the original sequestrene sample by plasma ferritin assay and haemoglobinopathy screening could lead to a more efficient and cost-effective laboratory service for primary care and maternity services.
DOC 40913091 — GENOTYPING OF THALASSEMIA IN MICROCYTIC HYPOCHROMIC ANEMIA PATIENTS FROM SOUTHWEST REGION OF IRAN
[0] Objective: To evaluate the frequency of α -gene, s-gene, and hemoglobin variant numbers in subjects with Microcytic hypochromic anemia.
[1] Methodology: In total out of 850, 340 subjects with microcytic hypochromic anemia [MCV<80fl; MCH<27pg] from Southwest part of Iran, were studied in Research Center of Thalassemia and Hemoglobinopathies (RCTH) which is the only center working on hematology and oncology in Southwest (Khuzestan) region of Iran.
[2] These include 325 individuals: 171 with Beta-thalassemia trait, 88 with Alpha-thalassemia trait, 13 with thalassemia major, 11 with hemoglobin variants (HbS, HbC, and HbD Punjab ) and 42 with iron-deficiency anemia.
[3] The rest 15 patients diagnosed with no definite etiology.
[4] Results: Genotyping for -α 3.7 , -α 4.2 , – α PA , - α 5NT and - - MED was done with gap-PCR.
[5] The overall frequency of - α 3.7 deletion in 325 individuals is 20%.
[6] Genotyping for 23 most known s-gene mutations was done with direct mutation analysis by Amplification Refractory Mutation System (ARMS).
[7] The most frequent mutations were CD 36/37, IVS II-I, and IVS I-110 with 9.7%, 11.7%, and 3.5% respected frequencies in 340 patients.
[8] There was statistically significant difference between Beta-thalassemia trait and Beta-thalassemia Major in case of MCV (p- value = 0.25) and MCH (P–value =0.23) indices, and also MCH index between Beta-thalassemia trait and Hb Variants (P-value = 0.04).
[9] Conclusion: The α -gene and s-gene mutation is quite common in the Southwest part of Iran.
[10] Molecular genotyping of α -thalassemia and s-thalassemia help to diagnose unexplained microcytosis, and thus prevent unnecessary iron supplementation.

**Сырой ответ:**
```text
{
  "label": "CONTRADICT",
  "doc_id": "18174210",
  "sentences": [
    8
  ]
}
```

**Диагностика:** mode=rag, parse_status=valid, predicted=CONTRADICT, correct_label=True, correct_citation=False.


### Ошибка на утверждении NOINFO

**Claim 36 (NOINFO):** A deficiency of vitamin B12 increases blood levels of homocysteine.

**Top-3:**
- rank 1: doc_id=18557974, score=0.795908
- rank 2: doc_id=21636085, score=0.790268
- rank 3: doc_id=33409100, score=0.789288

**Переданный контекст:**

DOC 18557974 — British Journal of Nutrition (2003), 89, 295–301 q The Authors 2003 DOI: 10.1079/BJN2002776 Plasma homocysteine concentration is decreased by dietary intervention*
[0] High plasma total homocysteine (tHcy) concentration is reported to be a risk factor for vascular diseases.
[1] We investigated the extent to which serum folate and plasma tHcy respond to a high intake of natural folate from food.
[2] Thirty-seven healthy females volunteered t o participate in a crossover dietary intervention.
[3] The study included a baseline period and two 5-week diet periods (low- and high-folate diets) with a 3-week washout in between.
[4] The low-folate diet contained one serving of both vegetables and fruit/d, while during the high-folate diet the subjects ate at least seven servings of vegetables, berries, and citrus fruit/d.
[5] Serum and erythrocyte (RBC) folate, serum vitamin B (12), and plasma tHcy concentrations were measured at the base-line and at the end of each diet period.
[6] The mean concentrations of serum and RBC folate were 11.0 (SD 3.0) nmol/l and 412 (SD 120) nmol/l at the end of the low-folate diet and 78 (95 % CI 62, 94) % and 14 (95 % CI 8, 20) % higher in response to the high-folate diet (P< 0.001).
[7] The serum concentration of vitamin B12 remained unchanged during the intervention.
[8] The mean plasma tHcy concentration was 8.0 pmol/ at the end of the low-folate diet and decreased by 13 (95% CI 9, 18) % in response to the high-folate diet (P<0.001).
[9] In conclusion, a diet high in fresh berries, citrus fruit, and vegetables effectively increases serum and RBC folate and decreases plasma homocysteine.
DOC 21636085 — The effect of folic acid supplementation on plasma homocysteine in an elderly population.
[0] BACKGROUND Increased plasma homocysteine is associated with coronary artery disease, peripheral vascular disease and venous thrombosis.
[1] Folic acid is the most effective therapy for reducing homocysteine levels.
[2] The lowest effective supplement of folic acid is not known, particularly for the elderly who have the highest prevalence of these conditions.   
[3] AIM To explore the effects of daily supplements of 0, 50, 100, 200, 400 and 600 microg folic acid on plasma homocysteine in an elderly population.   

[4] DESIGN Randomized double-blind placebo-controlled trial.   

[5] METHODS Participants (n=368) aged 65-75 years were randomly allocated to receive one of the treatments for 6 weeks.
[6] Plasma homocysteine was recorded after 3 weeks and 6 weeks of supplementation.   

[7] RESULTS Only the 400 microg and 600 microg groups had significantly lower homocysteine levels compared to placebo (p=0.038 and p<0.001, respectively).
[8] Using multiple linear regression and each individual's total folic acid intake (diet plus supplement), a total daily folic acid intake of 926 microg per day would be required to ensure that 95% of the elderly population would be without cardiovascular risk from folate deficiency.   
[9] DISCUSSION A daily folic acid intake of 926 microg is unlikely to be achieved by diet alone.
[10] Individual supplementation or fortification of food with folic acid will be required to reach this target.
DOC 33409100 — Effect of homocysteine lowering on mortality and vascular disease in advanced chronic kidney disease and end-stage renal disease: a randomized controlled trial.
[0] CONTEXT High plasma homocysteine levels are a risk factor for mortality and vascular disease in observational studies of patients with chronic kidney disease.
[1] Folic acid and B vitamins decrease homocysteine levels in this population but whether they lower mortality is unknown.   

[2] OBJECTIVE To determine whether high doses of folic acid and B vitamins administered daily reduce mortality in patients with chronic kidney disease.   

[3] DESIGN, SETTING, AND PARTICIPANTS Double-blind randomized controlled trial (2001-2006) in 36 US Department of Veterans Affairs medical centers.
[4] Median follow-up was 3.2 years for 2056 participants aged 21 years or older with advanced chronic kidney disease (estimated creatinine clearance < or =30 mL/min) (n = 1305) or end-stage renal disease (n = 751) and high homocysteine levels (> or = 15 micromol/L).   

[5] INTERVENTION Participants received a daily capsule containing 40 mg of folic acid, 100 mg of pyridoxine hydrochloride (vitamin B6), and 2 mg of cyanocobalamin (vitamin B12) or a placebo.   

[6] MAIN OUTCOME MEASURES The primary outcome was all-cause mortality.
[7] Secondary outcomes included myocardial infarction (MI), stroke, amputation of all or part of a lower extremity, a composite of these 3 plus all-cause mortality, time to initiation of dialysis, and time to thrombosis of arteriovenous access in hemodialysis patients.   

[8] RESULTS Mean baseline homocysteine level was 24.0 micromol/L in the vitamin group and 24.2 micromol/L in the placebo group.
[9] It was lowered 6.3 micromol/L (25.8%; P < .001) in the vitamin group and 0.4 micromol/L (1.7%; P = .14) in the placebo group at 3 months, but there was no significant effect on mortality (448 vitamin group deaths vs 436 placebo group deaths) (hazard ratio [HR], 1.04; 95% CI, 0.91-1.18).
[10] No significant effects were demonstrated for secondary outcomes or adverse events: there were 129 MIs in the vitamin group vs 150 for placebo (HR, 0.86; 95% CI, 0.67-1.08), 37 strokes in the vitamin group vs 41 for placebo (HR, 0.90; 95% CI, 0.58-1.40), and 60 amputations in the vitamin group vs 53 for placebo (HR, 1.14; 95% CI, 0.79-1.64).
[11] In addition, the composite of MI, stroke, and amputations plus mortality (P = .85), time to dialysis (P = .38), and time to thrombosis in hemodialysis patients (P = .97) did not differ between the vitamin and placebo groups.   

[12] CONCLUSION Treatment with high doses of folic acid and B vitamins did not improve survival or reduce the incidence of vascular disease in patients with advanced chronic kidney disease or end-stage renal disease.   

[13] TRIAL REGISTRATION clinicaltrials.gov Identifier: NCT00032435.

**Сырой ответ:**
```text
{
  "label": "CONTRADICT",
  "doc_id": "18557974",
  "sentences": [
    8
  ]
}
```

**Диагностика:** mode=rag, parse_status=valid, predicted=CONTRADICT, correct_label=False, correct_citation=False.


## Выводы
Заполнить выводы по фактическим результатам; улучшение Accuracy не предполагается заранее.

## Кодогенерация и проверки
Код подготовлен с помощью ChatGPT; перед запуском выполнены unit-тесты метрик, парсера JSON, контроля ссылок и сборки контекста.
