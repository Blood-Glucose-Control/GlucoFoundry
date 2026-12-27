# Dataset catalog: CGM cohorts beyond type 1 diabetes

This page lists the CGM datasets the group has surveyed for people **without type 1
diabetes**: type 2 diabetes, prediabetes and no diabetes. It records what each one
holds, how to get it, and whether GlucoFoundry can load it yet.

- **8 have a loader**, 3 have a loader planned and
  5 need a decision first.
- The type 1 datasets GlucoFoundry loads are not listed here. See
  [Supported Datasets](data-preparation.md#supported-datasets).
- The umbrella issue is [#191](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/191).

## How to read the tables

- Cohort sizes, devices and covariates come from the group's survey of the papers
  and dataset pages. A dash means the source does not report that count.
- **Checked against the source** lines were read on the dataset's own page on
  2026-12-24. Where they disagree with the survey, trust the checked line.
- For a dataset with a loader, the loader's README is the authority on what is
  actually read and on its caveats. **From the loader** and **From the issue**
  lines repeat points established there.
- Access levels: *Open download* needs no account. *Registered download* needs a
  form or an account. *Controlled application* needs an approved request or a
  signed agreement.

## Datasets with a loader

| Dataset | Tracking | Total | T2D | Prediabetes | No diabetes | CGM device | Interval | Wear | Access |
|---|---|---|---|---|---|---|---|---|---|
| **BIG IDEAs Lab**<br>Cho et al. 2026, USA | loader [`big_ideas`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/big_ideas) | 16 | — | 8 | 8 | Dexcom G6 | 5 min | 8-10 days | Open download |
| **BUT CGM**<br>Saclova et al. 2026, Czech Republic | loader [`but_cgm`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/but_cgm) | 60 | — | — | 60 | Dexcom G7 | 5 min | 10 days | Open download |
| **CGMacros**<br>Gutierrez-Osuna et al. 2025, USA | loader [`cgmacros`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/cgmacros) | 45 | 14 | 16 | 15 | Dexcom G6 Pro<br>Abbott FreeStyle Libre Pro | Dexcom: 5 min<br>Abbott: 15 min | 10 days, blinded | Open download |
| **CGMND**<br>Shah et al. 2019, USA | loader [`shah_2019`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/shah_2019) | 153 | — | — | 153 | Dexcom G6 | 5 min | up to 10 days, blinded (mean 8 days) | Registered download |
| **Colás 2019**<br>Colás et al. 2019, Spain | loader [`colas_2019`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/colas_2019) | 208 | — | — | — | Medtronic MiniMed iPro | 5 min | ≥24 hours (48 hours in 191 of 208) | Open download |
| **Hall 2018 (Glucotypes)**<br>Hall et al. 2018, USA | loader [`hall_2018`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/hall_2018) | 57 | 5 | 14 | 38 | Dexcom G4 | 5 min | 2-4 weeks | Open download |
| **ShanghaiT2DM**<br>Zhao et al. 2023, China | loader [`shanghai_t2dm`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/shanghai_t2dm) | 100 | 100 | — | — | Abbott FreeStyle Libre H | 15 min | 3-14 days per recording period | Open download |
| **Sugimoto 2025**<br>Sugimoto et al. 2025, Japan | loader [`sugimoto_2025`](https://github.com/Blood-Glucose-Control/GlucoFoundry/tree/main/src/data/diabetes_datasets/sugimoto_2025) | 64 | — | — | — | Medtronic iPro | 5 min | minimum 72 hours | Open download |

### BIG IDEAs Lab

*BIG IDEAs Lab glycemic variability & wearable device data*. Cho et al. 2026. [data](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/)

- **Cohort:** Inclusion: 16 individuals age 35-65 with A1C between 5.2-6.4% (normal to pre-diabetic)
- **Other data collected:** HbA1c, sex; Physiological measurements collected via Empatica E4 wristband; Patient recorded food logs via provided template
- **Licence or terms:** Open Data Commons Attribution License (ODC-By) v1.0
- **Survey notes:** Determine feasibility and effectiveness of wearable devices to detect early physiological changes prior to pre-diabetes
- **From the loader:** The loader reads glucose and the food log. The wristband data (heart rate, accelerometer) is not loaded yet: [#269](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/269).

### BUT CGM

*Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database (BUT CGM)*. Saclova et al. 2026. [data](https://physionet.org/content/but-cgm/1.0.0/)

- **Cohort:** Inclusion: 60 healthy individuals between 20-46 years
- **Other data collected:** Cardiovascular measurements via ECG and cardiopulmonary exercise testing; Movement data via 3-axis accelerometry; Steps, physical activity, sleep via sports watches; Food logs via smartphone app Dine4Fit
- **Licence or terms:** Creative Commons Attribution 4.0 International Public License
- **Survey notes:** Create a public dataset relating interstitial glucose, cardiac electrophysiology, physical activity, sleep and dietary intake in free-living conditions

### CGMacros

*CGMacros: a scientific dataset for personalized nutrition and diet monitoring*. Gutierrez-Osuna et al. 2025. [data](https://physionet.org/content/cgmacros/1.0.0/)

- **Cohort:** Inclusion: 45 individuals (age range: 18-69) with no diabetes, pre-diabetic, and type II diabetes
- **Other data collected:** BMI, HbA1c, fasting glucose/insulin/triglyceride/cholesterol, age, gender, race; Food logs via MyFitnessPal and WhatsApp pictures; Stool samples; Activity via Fitbit Sense
- **Licence or terms:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License
- **Survey notes:** Create a public dataset containing CGM data, food intake, physical activity, anthropometric measurements, demographic information, and health parameters

### CGMND

*Continuous Glucose Monitoring Profiles in Healthy Nondiabetic Participants: A Multicenter Prospective Study (CGMND)*. Shah et al. 2019. [paper](https://doi.org/10.1210/jc.2018-02763) · [data](https://public.jaeb.org/dataset/559)

- **Cohort:** Inclusion: healthy, non-obese children and adults (enrolled characteristics: age 7-80 years) aged ≥6 years without diabetes (point-of-care HbA1c <5.7%). Exclusion: pregnancy, chronic illness or medications affecting glucose metabolism.
- **Other data collected:** Age, sex, race/ethnicity; BMI; HbA1c (point-of-care and central lab); Islet autoantibodies; First-degree relative with type 1 diabetes; Provided daily log: exercise, meal and snack times, sleep and wake times; Blood glucose meter calibration readings
- **Licence or terms:** Jaeb Center for Health Research public dataset terms of use (attribution required)
- **Survey notes:** Study purpose: establish reference CGM ranges in different non-diabetic age groups using newer devices
- **Checked against the source:** Jaeb lists it as "Glucose Sensor Profiles in Healthy Non-Diabetic Subjects". Download needs a short form and acceptance of the Jaeb terms.
- **From the loader:** The loader returns 152 participants: the paper's 153, less one with misdated readings. The source has sensor data for 169. The loader follows the paper's 16 exclusions: 12 not in its healthy cohort (central-lab HbA1c of 5.7%, or an islet autoantibody) and 4 with under 24 hours of readings between midnight and 6 am. Glucose only; the meter readings and daily logs are not loaded.

### Colás 2019

*Detrended Fluctuation Analysis in the prediction of type 2 diabetes mellitus in patients at risk: Model optimization and comparison with other metrics*. Colás et al. 2019. [data](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0225817#sec018)

- **Cohort:** Inclusion: 208 patients aged >18 and <85 years with a previous diagnosis of essential hypertension. Exclusion: previous diagnosis of diabetes mellitus or treatment with antidiabetic drugs. 17 developed T2DM during follow-up (median 33 months).
- **Other data collected:** Gender, age, BMI, HbA1c, fasting glucose, follow-up period
- **Licence or terms:** Creative Commons Attribution 4.0 International Public License
- **Survey notes:** Create a time series model with detrended fluctuation analysis to predict development of T2DM
- **From the loader:** The source gives no group counts: participants are hypertensive outpatients without a diabetes diagnosis. It gives the time of day but no dates.

### Hall 2018 (Glucotypes)

*Glucotypes reveal new patterns of glucose dysregulation*. Hall et al. 2018. [data](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.2005143)

- **Cohort:** Inclusion: 57 healthy adults with no prior diagnosis of diabetes, free of major organ disease, chronic inflammatory conditions, malignancy or uncontrolled hypertension. Exclusion: eating disorder, bariatric surgery, weight-loss or diabetogenic medications, recent unstable weight. Groups assigned at screening by HbA1c, fasting glucose or 2-hour OGTT glucose. During screening, 5 met the criteria for type 2 diabetes and 14 met the criteria for prediabetes.
- **Other data collected:** Age, sex, BMI; Fasting glucose, HbA1c, insulin, lipid panel, high-sensitivity C-reactive protein; 75 g OGTT with glucose, insulin and C-peptide at 0, 30 and 120 min; Insulin resistance via steady-state plasma glucose (SSPG) test; Food intake from standardized breakfasts (cornflakes and milk, peanut butter sandwich, protein bar)
- **Licence or terms:** Creative Commons Attribution 4.0 International Public License
- **Survey notes:** Use CGM data to classify patients into "gluco-types" (groups that have different glycemic responses) to identify heterogeneity within patients

### ShanghaiT2DM

*Chinese diabetes datasets for data-driven machine learning (ShanghaiT2DM)*. Zhao et al. 2023. [paper](https://doi.org/10.1038/s41597-023-01940-7) · [data](https://doi.org/10.6084/m9.figshare.20444397.v3)

- **Cohort:** Inclusion: 100 adults >18 years with diagnosed type 2 diabetes. Exclusion: alcohol or drug abuse
- **Other data collected:** Age, sex, height, weight, BMI, smoking and drinking history, diabetes duration, complications, comorbidities, hypoglycemia events, medications; Fasting and 2-hour postprandial glucose, C-peptide and insulin; HbA1c, glycated albumin, lipid panel, kidney function, fingerstick capillary glucose, blood ketone; Food logs with self-reported times and weighed food intake
- **Licence or terms:** None stated on the figshare record. The paper is CC BY 4.0 and says the datasets were made publicly available for research purposes
- **Survey notes:** Develop a publicly available dataset of CGM data from T1DM and T2DM patients in real life.
- **From the loader:** The loader returns all 100 patients, with the 109 recording periods kept as stretches of one series per patient. It loads glucose, meal times, pump boluses and short- or rapid-acting insulin injections, and sex, age, BMI, diabetes duration and HbA1c. Long-acting and premixed insulin, pump basal rates, capillary glucose, ketones, tablets and the food text are not loaded yet. The authors uploaded the archive to figshare twice; the later upload has 175 more readings in two tables, and the loader reads either. The same archive holds ShanghaiT1DM (12 patients with type 1 diabetes), which has its own loader, `shanghai_t1dm`.

### Sugimoto 2025

*Improved detection of decreased glucose handling capacities via continuous glucose monitoring-derived indices*. Sugimoto et al. 2025. [paper](https://www.nature.com/articles/s43856-025-00819-5) · [data](https://zenodo.org/records/15067145)

- **Cohort:** Inclusion: 64 individuals >20 years without prior diabetes diagnosis. Exclusion: medications affecting glucose metabolism, psychiatric disorders, pregnancy or breastfeeding. Glucose tolerance classified by 75 g OGTT.
- **Other data collected:** BMI, abdominal circumference, body fat percentage, blood pressure; Fasting glucose, HbA1c, lipid panel; 75 g OGTT with glucose and insulin at 0, 30, 60, 90 and 120 min; Hyperglycemic and hyperinsulinemic-euglycemic clamps (insulin secretion, sensitivity and clearance)
- **Licence or terms:** Creative Commons Attribution 4.0 International Public License
- **Survey notes:** Clamp tests measure the body's insulin secretion and insulin sensitivity response, but are expensive to do. This study estimated clamp test responses using CGM data.
- **From the loader:** The data file carries no group labels. Sugimoto reuses Hall 2018 as its validation set, so do not count the two as independent cohorts.

## Loader planned

Each of these has an issue describing the loader to write.

| Dataset | Tracking | Total | T2D | Prediabetes | No diabetes | CGM device | Interval | Wear | Access |
|---|---|---|---|---|---|---|---|---|---|
| **CGMND young children**<br>DuBose et al. 2022, USA | [#271](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/271) | 39 | — | — | 39 | Dexcom G6 Pro | 5 min | up to 10 days, blinded | Registered download |
| **AI-READI**<br>Owsley et al. 2025, USA | [#273](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/273) | 4048 | — | — | 1191 | Dexcom G6 | 5 min | up to 10 days, blinded | Registered download |
| **mcPHASES**<br>Lin et al. 2026, Canada | [#274](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/274) | 42 | — | — | 42 | Dexcom G6 | 5 min | 3 months (January-April 2022) | Controlled application |

### CGMND young children

*Continuous Glucose Monitoring Profiles in Healthy, Nondiabetic Young Children (CGMNDYoungChildren)*. DuBose et al. 2022. [paper](https://doi.org/10.1210/jendso/bvac060) · [data](https://public.jaeb.org/dataset/593)

- **Cohort:** Inclusion: healthy children (enrolled characteristics: age 1-6 years) without diabetes (point-of-care HbA1c <5.7%), BMI 10th-90th percentile for age and sex. Exclusion: chronic illness or medications affecting glucose metabolism.
- **Other data collected:** Age, sex, race/ethnicity; BMI percentile; HbA1c (point-of-care and lab); Islet autoantibodies; First-degree relative with type 1 diabetes; Provided daily log: bedtime and wake time
- **Licence or terms:** Jaeb Center for Health Research public dataset terms of use (attribution required)
- **Survey notes:** Available data needs to be confirmed. Study purpose: establish reference CGM ranges in non-diabetic, very young children
- **Checked against the source:** Jaeb lists it as "A Study to Assess Continuous Glucose Sensor Profiles in Healthy Non-Diabetic Participants Aged <7 Years". Same access as CGMND.

### AI-READI

*Cross-sectional design and protocol for Artificial Intelligence Ready and Equitable Atlas for Diabetes Insights (AI-READI)*. Owsley et al. 2025. [paper](https://doi.org/10.1136/bmjopen-2024-097449) · [data](https://fairhub.io/datasets/5)

- **Cohort:** Inclusion: adults aged ≥40 years (enrolled characteristics: mean age 61.6 years) with either no diabetes, prediabetes or type 2 diabetes. Exclusion: type 1 diabetes, pregnancy or gestational diabetes.
- **Other data collected:** Age; sex, race/ethnicity, medications and zip code; Diabetes group; Surveys, including social determinants of health; Vitals and physical measurements; Blood and urine labs, including HbA1c; Retinal imaging (color photography, OCT, OCT angiography, FLIO); 12-lead ECG; Cognition (MoCA), monofilament and vision tests; Garmin activity tracker: heart rate, activity, sleep, stress; Home environmental sensor: air quality; Electronic health records and genomics
- **Licence or terms:** AI-READI Data License Agreement (custom; type 2 diabetes research only); Data Transfer and Use Agreement for restricted data
- **Survey notes:** Available data needs to be confirmed. Group counts derived from v4.0.0: no diabetes 1191; prediabetes or lifestyle-controlled diabetes 1061; diabetes with oral or non-insulin injectable 1353; diabetes with insulin 443. Study purpose: collect cross-sectional data on T2DM patients to help with AI research
- **Checked against the source:** Version 4.0.0 (2026-11-30) has 4,048 participants and is 8.28 TB in total; CGM is one Open mHealth JSON file per participant. The licence limits use to type 2 diabetes related research. Sex, race, ethnicity and medications are in a restricted tier that needs a signed agreement.

### mcPHASES

*A longitudinal dataset of physiological, hormonal, metabolic, and self-reported menstrual health data (mcPHASES)*. Lin et al. 2026. [paper](https://doi.org/10.1038/s41597-026-06805-3) · [data](https://physionet.org/content/mcphases/)

- **Cohort:** Inclusion: 42 menstruating adults over 18 (enrolled characteristics: mean age 20.9 years) conducted over two 3-month intervals (1/2022-4/2022, 7/2024-10/2024). Exclusion: diabetes, hormonal therapy, contraception.
- **Other data collected:** Age, gender, ethnicity, education, age at menarche, height, weight; Daily urine hormones (LH, estrogen and progesterone metabolites) and cycle phase; Daily symptom diary: cramps, mood, flow, sleep quality, stress; Fitbit Sense: heart rate, activity, sleep, skin temperature, respiratory rate, stress
- **Licence or terms:** PhysioNet Credentialed Health Data License 1.5.0
- **Survey notes:** Available data needs to be confirmed. CGM only in interval 1 (2022). Study purpose: study physiological changes during menstruation
- **Checked against the source:** Version 1.0.1 (2026-11-23). Needs PhysioNet credentialing, CITI training and a signed DUA. 42 participants are released; CGM was worn only in the 2022 interval. Dates are replaced by a day-in-study number.

## Needs a scoping decision

Access terms or the content of the public files are unclear. Each issue lists what
to find out before anyone writes a loader.

| Dataset | Tracking | Total | T2D | Prediabetes | No diabetes | CGM device | Interval | Wear | Access |
|---|---|---|---|---|---|---|---|---|---|
| **DIAMOND (type 2)**<br>Beck et al. 2017, USA, Canada | [#272](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/272) | 158 | 158 | — | — | Dexcom G4 Platinum | 5 min | 2-week blinded baseline, then 24 weeks (CGM group) or 1 blinded week after weeks 12 and 24 (control group) | Registered download |
| **OMIX002493**<br>Zhou (data submitter) 2022, China | [#277](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/277) | 60 | 60 | — | — | Not reported | Not reported | Not reported | Controlled application |
| **GRADE CGM substudy**<br>Nathan et al. 2024, USA | [#275](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/275) | 1454 | 1454 | — | — | Abbott FreeStyle Libre Pro | 15 min | up to 14 days, blinded | Controlled application |
| **Human Phenotype Project**<br>Reicher et al. 2025, Israel | [#276](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/276) | 10735 | — | — | — | Abbott FreeStyle Libre Pro | 15 min | 2 weeks | Controlled application |
| **Tidepool Big Data Donation Project**<br>Tidepool (data steward), Not reported | [#278](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/278) | not reported | — | — | — | Multiple (any CGM connected to a Tidepool account) | Device-dependent | Real-world use, varies by donor | Controlled application |

### DIAMOND (type 2)

*Continuous Glucose Monitoring Versus Usual Care in Patients With Type 2 Diabetes Receiving Multiple Daily Insulin Injections: A Randomized Trial (DIAMOND)*. Beck et al. 2017. [paper](https://doi.org/10.7326/M16-2855) · [data](https://public.jaeb.org/dataset/592)

- **Cohort:** Inclusion: adults ≥25 years (enrolled characteristics: age 35-79, HbA1c 7.5-9.9%) with type 2 diabetes on multiple daily insulin injections for ≥1 year; randomized to CGM (79) or usual care (79) for 24 weeks. Exclusion: personal real-time CGM or insulin pump in the prior 3 months, new glucose-lowering drug in the prior 3 months, premixed insulin in the prior 6 months, pregnancy, eGFR <45, hospitalization or ER visit for uncontrolled diabetes in the prior 6 months.
- **Other data collected:** Age, sex, race/ethnicity, education; Weight, BMI, diabetes duration, comorbidities, C-peptide; HbA1c (central lab) at baseline, 12 and 24 weeks; Insulin dose and injections per day; non-insulin medications; Blood glucose meter readings; Questionnaires: hypoglycemia unawareness, fear and confidence; diabetes distress; quality of life (EQ-5D-5L, WHO-5); CGM satisfaction
- **Licence or terms:** Jaeb Center for Health Research public dataset terms of use (attribution required)
- **Survey notes:** Available data needs to be confirmed. Study purpose: evaluate effectiveness of CGM in adults with T2DM receiving daily insulin
- **Checked against the source:** The linked Jaeb record is titled "Combined DIAMOND Type 1, DIAMOND Type 2, HypoDE, and REPLACE-BG Glucose Management Indicator (GMI) Dataset". It is not the type 2 trial alone, and it may hold summaries, not readings. REPLACE-BG is already loaded as `aleppo_2017`.

### OMIX002493

*Continuous Glucose Monitoring Dataset for Patients with Type 2 Diabetes (OMIX002493)*. Zhou (data submitter) 2022. [data](https://ngdc.cncb.ac.cn/omix/release/OMIX002493)

- **Cohort:** Inclusion: 60 patients with type 2 diabetes.
- **Other data collected:** Not reported
- **Licence or terms:** NGDC OMIX controlled access (free for academic use only)
- **Survey notes:** Available data needs to be confirmed. No publication; device, sampling interval and wear duration not reported. Study purpose: unknown, seems to be a CGM dataset for T2DM patients
- **Checked against the source:** One controlled-access CSV of 455.7 KB for 60 patients. No publication, licence or device information on the record.

### GRADE CGM substudy

*Relationship Between Average Glucose Levels and HbA1c Differs Across Racial Groups: A Substudy of the GRADE Randomized Trial (GRADE CGM substudy)*. Nathan et al. 2024. [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655407/) · [data](https://repository.niddk.nih.gov/study/151)

- **Cohort:** Inclusion: 1454 GRADE participants with type 2 diabetes (HbA1c 6.8-8.5%) < 10 years diagnosed at age ≥30. Exclusion: suspected type 1/gestational/secondary diabetes, recent treatment of diabetes medication other than metformin, >10 years treatment with metformin.
- **Other data collected:** Age, sex, race/ethnicity, BMI, diabetes duration; Randomized medication and dose; metformin dose; rescue insulin; HbA1c and glycated albumin right after CGM; 75-g oral glucose tolerance test; eGFR and urine albumin-to-creatinine ratio; Hypoglycemia symptom diary; Main GRADE data: about 5 years of glycemic, cardiovascular and kidney outcomes
- **Licence or terms:** NIDDK Central Repository Data Use Agreement
- **Survey notes:** Available data needs to be confirmed. CGM data are not in the standard GRADE package and must be requested separately. Sub-study of GRADE study; rest of GRADE dataset does not contain CGM data. Study purpose: determine differences in average glucose levels and HbA1c across different racial groups
- **Checked against the source:** Not checked: the repository and the paper blocked automated reading.

### Human Phenotype Project

*Deep phenotyping of health–disease continuum in the Human Phenotype Project (HPP)*. Reicher et al. 2025. [paper](https://doi.org/10.1038/s41591-025-03790-9) · [data](https://humanphenotypeproject.org/data-access)

- **Cohort:** Inclusion: volunteers aged 40-70 years (enrolled characteristics: mean age 51.4 years). Exclusion: major chronic disease or malignancy, pregnancy, recent antibiotics.
- **Other data collected:** Age, sex, sociodemographics, lifestyle, medical and family history (questionnaires); Earlier blood tests from health records; App logs during CGM: diet, medications, physical activity, sleep; Anthropometrics, blood pressure, DXA body composition, hand grip, gait; Blood tests, including HbA1c; Home sleep test (3 nights), ECG, fundus imaging, liver and carotid ultrasound, voice recording; Gut, oral and vaginal microbiome; genetics, RNA-seq, metabolomics, proteomics
- **Licence or terms:** Pheno.AI data access agreement (non-commercial use; secure cloud environment)
- **Survey notes:** Available data needs to be confirmed. N = participants connected to CGM up to Dec 2024; diabetes and prediabetes counts not reported. Main cohort excludes diabetes; separate disease sub-cohorts exist. Information was collected from related studies: Shilo 2021 (10K cohort profile), Keshet 2023 (CGMap), Shilo 2024. Study purpose: extensive longitudinal profiling of humans (including genetics, transcriptomics, microbiome, immune profiling, etc)
- **Checked against the source:** Access is by contacting Pheno.AI, which offers a trusted research environment. Whether individual-level data can be exported is not stated.

### Tidepool Big Data Donation Project

*Tidepool Big Data Donation Project*. Tidepool (data steward). [data](https://www.tidepool.org/bigdata)

- **Cohort:** Inclusion: Tidepool users with diabetes who opt in to donate their device data.
- **Other data collected:** Donor-dependent
- **Licence or terms:** Tidepool data licensing agreement (paid license)
- **Survey notes:** Available data needs to be confirmed. Datasets are licensed for a fee. Study purpose: enable device users to provide/donate their data to a large dataset
- **Checked against the source:** Datasets are licensed for a fee after an interest form and a licensing agreement. The page gives no donor count or breakdown by diabetes type.

Two more candidates were scoped earlier and are not in the survey, because their
public files are not continuous CGM: Park et al. 2025 ([#211](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/211))
and Metwally et al. 2024 ([#212](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/212)).

## Column definitions

| Column | Definition |
|---|---|
| Study Title | Title of the study or name of the dataset. |
| Authors | Authors of the primary publication describing the dataset. |
| Year | Year of the primary publication or data release. |
| Country | Country or countries where participants were recruited. |
| Patient Study Cohort Criteria | How the study defined or recruited its non-diabetic, pre-diabetic and type II diabetic groups |
| N_total | Total number of participants in the study. |
| N_T2DM | Number of participants with type 2 diabetes. |
| N_Prediabetes | Number of participants with prediabetes. |
| N_NonDiabetic | Number of participants without diabetes. |
| CGM Device | Make and model of the continuous glucose monitor (e.g., Dexcom G6, FreeStyle Libre Pro). |
| Sampling Interval | Minutes between consecutive CGM readings (e.g., 5, 15). |
| Wear Duration | Length of CGM wear per participant (e.g., 14 days). |
| Measured covariates | Other data collected alongside CGM (e.g., HbA1c, meals, insulin, physical activity, demographics). |
| Access level | How the data can be obtained (select from the dropdown): Open download, Registered download, Controlled application, Author request, Not shared, Not yet released, or Unknown. |
| License | License or data use terms governing reuse (e.g., CC BY 4.0, DUA required). |
| Study Link | Link to the primary publication, followed by the data location in parentheses when the data are hosted elsewhere. |
| Notes | Caveats about the entry, e.g., details still to be confirmed. |

## Adding or updating a dataset

1. Open an issue with the **New dataset** template and link it from
   [#191](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/191).
2. Add or update the dataset's row and section on this page in the same pull
   request as the loader.
3. Follow the
   [Dataset Implementation Quality Checklist](../../architecture/dataset-implementation-quality-checklist.md).
