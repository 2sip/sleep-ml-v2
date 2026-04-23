These are instructions for coding a machine learning model to analyze sleep data.

Data characteristics:
-  The training datasets are available in ./data/training_set. They are three sub-directories viz. physiological_data, algorithmic_annotations, human_annotations.
-  Each of the above three sub-directories have site specific  sub-directories. For example ./data/training_set/physiological_data has three sub-directories one for each site I0002, I0006 and S0001. alogirthmic_annotations and human_annotations also have the same directory structure.
- Each file in the site specific sub-directory in the physiological_data directory is an edf file recording of sleep parameters of an individual patient for one episode (typically 8 hours).
- There is a demographics.csv file in ./data/training_set and ./data/supplementary_set which has meta information about each patient.
- Each patient record in the demographics.csv file has an attribute named as Cognitive_Impairment, which is the target of our training.
- The file name of the patients' recording can be formed from the fields available in the demographics.csv file For example: sub-<SiteId><BDSPPatientID>_ses-1.edf is the name of the edf file in the the directory .data/training_set/physiological_data/<SiteId>/ for patient with ID <BDPSPatientId>. There could be a _ses-1 or _ses_2 file but not both for a given patient. The human annotations of this recording are in the file sub-<SiteId><BDSPPatientID>_ses-1_expert_annotations.edf in the ./data/training_set/human_annotations/<SiteId> directory. The annotations produced by CAISR software are in  the file sub-<SiteId><BDSPPatientId>_ses-1_caisr_annotations.edf in the ./data/training_set/algorithmic_annotations sub directory
-  There is another directory ./data/supplmentary_set, which has data for another two sites. The data in this directory should not be used for training. This data is to be used to understand the diversity of the data being provided. ./data/supplementary_set has the same directory structure as training_set.
-  The test and validation sets will come from some combination of the sites given in the sub-directories contained in training_set and supplementary_set 
- Each recording of a patient is in a separate edf file in the site specific sub-directory.
- There is a demographics.csv file in ./data/training_set and ./data/supplementary_set
- 
Data processing:
- training_set/physiological_data
  - Each site has possibly different naming convention the columns names in the edf files. These column names have to be normalized.
  - The readings in the recordings can be either floating values are  the value of difference between two electrodes. For example, if the column name is F3-M2 then the reading this column is the voltage between the two electrods F3 and M2. However if there are two columns F3 and M2 present in the edf file, then we need to compute a new column of data. The name of the new column is F3-M2 and the value for this column is value of F3 - value of M2. The column could also be names F3:M2. The names of the columns could upper, mixed or lower case. The names have to be noramlized.
  - We have to use the knowledge of PSG signals to figure what readings to be converted from floating voltages to potenials between different electrods.
  - The various electrical signals in different channels can have different low pass and high pass filters applied to them. Do not take the filter frequencies in the raw.info section of the edf file  but inspect the values for each channel in the _raw_extras division of the edf file.
  - The voltages are affected by line voltage frequency, so process the voltages using a notch filter at 50Hz and 60Hz.
  - Apply Butterworth filter to the electrical signals. According to sleep research the following are the frequency ranges for the sleep signals
    - EMG (muscular activity) 5Hz to 450Hz, our signal is provided at 200Hz
    - Respirations signals: 0.05Hz to 0.35Hz
    - ECG 0.1Hz to 100Hz
    - EEG 0.1Hz - 35Hz
  - Produce a compressed npz that can be used across multiple training sessions. The .npz files can be in one single directory presumably cache/training_set
-training_set/algorithmic_annotations
  - the channles represent the sleep stages assigned by CAISR software to the patient recording
  - the channles are 'arousal_caisr', 'caisr_prob_no-ar', 'caisr_prob_arous', 'limb_caisr', 'resp_caisr', 'stage_caisr', 'caisr_prob_n3', 'caisr_prob_n2', 'caisr_prob_n1', 'caisr_prob_r', 'caisr_prob_w'
  - the frequency of recording is 2Hz
  - the time channel in the edf file should be same as the the time channel in the edf file in the physiological_data sub-directory, these can be used to align data, another options is to upsample this data to the frequency at which the physiological_data will be sub-sampled.
  - these algorithmic signlas are part of the training input
-training_set/human_annotations
  - the channels represent the sleep stages assigned by expert to the patient recording.
  - these data do not form part of the training inputs
  - this data can be used as a auxilary head to steer training
  - the channel data may need to be upsampled just like algorithmic_annotations to match the frequency of the physiological_data
-supplementary_set/physiological_data
  - the physiological data is available  for two sites that are not present in the training_set
  - the recordings in the phyisological_data sub-directory should be processed in the same manner as training_set/physiological_data andproduce a cache of .npz files presumably in cce/supplementary_set
  - the number of recordings in the supplementary_set is an order of magnitude lower than the training_set
- the physiological_data will be downsample to 100Hz, this should be a selectable parameter to the data prepartion module
- the data preparaton will pad recordings with zeros at the end to make all recordings uniform in length of 8 hours (again a selectable parameter),

Dataset creation for training:
- the dataloader will produce a batch of NxBxCxT (N=Recording length 8hrs*60/5, B= 1 patient, C= 19 channels,, T = 5*60*100), absent values will be masked and  amsk is produced. this is for physiological data, for algorithmic and human annotations T will be 5*60*2 the N,b and C will be same as those for physiological data
- the data loader will produce two labels, congnitie impairment from demograhics.csv and site flag (5 sites = 3 in training set and 2 in supplementary set)

From CAISR annotations (already provided, train/val/test)
Sleep architecture

Total sleep time, sleep efficiency, sleep onset latency, REM latency, wake after sleep onset (WASO)
% time in each stage (W, N1, N2, N3, REM)
Number of stage transitions, stage transition entropy
Mean and variance of bout durations per stage
N3 distribution across the night (first third vs last third — healthy sleep has more N3 early)

Arousals (from arousal_caisr, 0.5 s resolution)

Arousal index (events/hour of sleep)
Arousals per stage
Mean arousal duration
Time between arousals (mean, CV)

Respiratory events (from resp_caisr, 1 s resolution)

AHI (apnea-hypopnea index), separately for OA, CA, MA, HY
RERA index
AHI in REM vs non-REM (REM-predominant OSA is clinically distinct)
AHI in supine vs other positions (if body position available)

Limb movements (from limb_caisr, 1 s resolution)

Periodic limb movement index
Isolated limb movement rate

CAISR probability-derived features

Mean and variance of caisr_prob_n3, caisr_prob_r, etc. — captures model uncertainty, which itself correlates with ambiguous/disrupted sleep
Entropy of stage-probability distribution per epoch, averaged

From raw physiological signals (you compute these)
EEG spectral

Relative power in δ (0.5–4 Hz), θ (4–8), α (8–13), σ (12–15 spindle band), β (15–30) per stage
Slow oscillation (<1 Hz) power in N3 — strongly linked to memory/cognition
Spindle density and amplitude in N2
EEG slowing ratio: (δ+θ)/(α+β) in wake — a known dementia biomarker

Heart rate variability (from ECG)

Time-domain: SDNN, RMSSD, pNN50
Frequency-domain: LF power, HF power, LF/HF ratio, separately for NREM/REM
Sample entropy, DFA α1
Nocturnal heart rate dipping

SpO₂ / oxygenation (if available in your signal set)

ODI (oxygen desaturation index)
Time below 90% SpO₂ (T90)
Mean and minimum SpO₂
Hypoxic burden (area under desaturation curve)

Respiratory

Respiratory rate mean and variance per stage
Breath-to-breath variability

Demographics (from CSV)

Age, sex, BMI, race, ethnicity — direct features. Age is likely the single strongest predictor; do not let your fancy model fail to beat age alone.

That gets you roughly 80–150 features per patient.
Model choices (in order)

Logistic regression with L1 — baseline-of-baselines. Tells you which features carry signal. Run this first.
LightGBM or XGBoost — the usual winner on tabular clinical data. Handles missing values natively (important when channels are absent), robust to feature scaling, gives SHAP importances.
Random forest — occasionally beats GBM, worth a five-minute run.
Ensemble — simple average of LR + GBM often adds a point of AUROC.

Code the logistic regression model with L1.

Cross-validate with group-wise stratification: split by patient, stratify by outcome, and if you want to stress-test domain shift, do leave-one-site-out CV across S0001/I0002/I0006. The gap between in-site and leave-site-out CV tells you how much the unseen-site test will hurt.
Workflow

Load demographics.csv, filter to rows where Cognitive_Impairment is non-null.
For each patient, load EDF + CAISR EDF, extract features into a row vector. Cache as a single parquet/CSV — reusable, tiny, no GPU needed.
Train LightGBM with 5-fold CV, early stopping on AUROC.
Compute SHAP, look at top features, sanity-check against sleep/dementia literature.
Try leave-one-site-out CV to estimate held-out-site performance.

IGNORE everything below
The model design:
- model input is NxBxCxT1 physiological signals, NxBxCxT2 algorithmic annotations
- model outputs: congintive impairment label, training vs supplementary site label
- there will be two classifier heads
  - one will generate the classification for congitive impairment (picked from the demographics.csv file)
  - second will generate NxBxCxT2 annotations to be compared aginst the NxBxCxt2 human annotations (this is a auxilary head for training purposes only)
- there will be a 4 layer  multi scale Squeeze and excite 1D CNN feature extractor to process the physiological signals, 
  - the input for the CNN is a B X C x T (where B is the batch size =1 (patient),  C is the number of channels = 19, T is the time step )
  - apply instancenorm1d on each channel before feeding to the squeeze excite block
  - this will be a squeeze and excite block with a reduction factor of 4, 2 fully connected blocks followed by a scaling up back to BxCxT
  - there will be a residual layer with layer normalization between the squeeze and excite block and the fully connected layers.
  - use ReLu as activation function where ever needed
  - T will be 5 min, at 100Hz rate, we will have 5*60*100= 30000 data points in one input
  - create mask for missing signals
- there will be another 4 layer 1D  CNN feature extractor to process the algorithmic annotations
  - input is BxCxT and output is BxCxT
  - T will be 5 min at 2Hz rate we will have 5*60*2 - 600 data points in one input
  - use dilation in the convolution
  - create mask for missing signals
- implement a cross attention transformer to query both ways between the physiological feature vector BxCxT1 and the algorithmic annotation vector BxCxT2
  - objective is to take the BxCxT physiological signals and the BxCxT annotations and produce a BxC representation for the entire 5 min
  - add positional encoding to the two signals to imbue the sense of time
- the next step in the model is to collect NxBxC tokens and process them through a LSTM / transformer  encoder followed by a 4 layer full connected classifier to produce the cognitive impairment label
- there will be a 4 layer full connected domain adversarial NN to identify if the given input is from one of the training sites or from one of the supplementary sites. there are total 5 sites so this is a multi label classifier. the gradients will back propogate into the CNN handling the physilogical signals but will not flow into the algorithmic annotations CNN since the supplementary sites do not hve algorithmic_annotations. 
- there will be a auxilary neural networkm(possibly fully connected that takes as input the BxCxT1 inputs from the physiological CNN) and produces BxCxT2 vectors of annotations. these annotations are used with the BxCxT2 human annotations and use to compute the loss and back propogate the gradients to align the physilogical signal CNN with the human annotations

Model metrics:
- AUROC for the congnitive impairment label is the primary metric
- loss on the auxilary head comparing with human annotations is the secondary metric
- h-divergence is the tertiary metric

More data is available at https://moody-challenge.physionet.org/2026/. The structure of the code should conform to (training, docker ...) instructions in https://moody-challenge.physionet.org/2026/submissions/
