# Compatibility matrix — 3.0.0a1

"Parity-tested" means the test suite compares MLE outputs with the framework's own outputs
for that model type. Both the native (`cpu`) and reference providers are compared, on every
exported method (`predict`, `predict_proba`, `predict_log_proba`, `decision_function`,
`transform`).

Tolerances: labels must be identical. Continuous outputs use rtol 1e-9 / atol 1e-9 against
float64 frameworks. Against XGBoost's float32 outputs the bound is rtol 1e-6, atol 1e-6 ×
max|output|. Anything not listed raises `UnsupportedModelError`; `mle.check_compatibility(model)`
reports the reason without writing a file.

Tested framework versions: scikit-learn 1.9.1 and 1.10.0, XGBoost 3.2.0 and 3.4.1, LightGBM 4.7.0, onnx 1.23.2,
NumPy 2.4.6, 2.5.4 and 2.5.5. Other versions are allowed by the version ranges in `pyproject.toml`, but have
not been tested.

## scikit-learn

| category | estimators | parity-tested | unsupported options |
|---|---|---|---|
| linear regression | LinearRegression, Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, ElasticNetCV, Lars, LarsCV, LassoLars, LassoLarsCV, LassoLarsIC, OrthogonalMatchingPursuit, BayesianRidge, ARDRegression, HuberRegressor, TheilSenRegressor, QuantileRegressor, SGDRegressor, PassiveAggressiveRegressor, LinearSVR, MultiTaskLasso, MultiTaskElasticNet | yes | — |
| linear classification | LogisticRegression, LogisticRegressionCV, SGDClassifier, Perceptron, RidgeClassifier, RidgeClassifierCV, PassiveAggressiveClassifier, LinearSVC, LinearDiscriminantAnalysis | yes (binary + multiclass) | `predict_proba` only where scikit-learn provides it (log_loss / modified_huber SGD, logistic, LDA) |
| trees & forests | DecisionTree{Classifier,Regressor}, ExtraTree{Classifier,Regressor}, RandomForest{Classifier,Regressor}, ExtraTrees{Classifier,Regressor} | yes | multi-output classifiers |
| boosting | GradientBoosting{Classifier,Regressor}, HistGradientBoosting{Classifier,Regressor} | yes, including NaN inputs (HGB) | custom `init` estimators; GBC losses other than log-loss; HGB categorical features; HGB links other than identity/log |
| naive Bayes | GaussianNB | yes | other NB variants |
| clustering | KMeans, MiniBatchKMeans | yes (`predict`, `transform`) | — |
| decomposition | PCA (incl. whiten), IncrementalPCA, TruncatedSVD | yes | KernelPCA |
| preprocessing | StandardScaler, MinMaxScaler (incl. `clip`), MaxAbsScaler, RobustScaler, Normalizer (l1/l2/max), Binarizer, PolynomialFeatures, OneHotEncoder, FunctionTransformer (identity only) | yes | OneHotEncoder with `handle_unknown='error'`, `drop`, infrequent categories, or non-numeric categories; FunctionTransformer with a Python `func` |
| imputation | SimpleImputer (incl. `add_indicator`), MissingIndicator | yes | `missing_values` other than NaN; MissingIndicator with `error_on_new=True` when new features could be missing |
| feature selection | VarianceThreshold, SelectKBest, SelectPercentile, SelectFpr/Fdr/Fwe, GenericUnivariateSelect, SelectFromModel, RFE, RFECV, SequentialFeatureSelector | yes | — |
| composition | Pipeline, ColumnTransformer (index, mask, slice or name selectors; `remainder` drop/passthrough), FeatureUnion (with weights), VotingRegressor | yes | VotingClassifier; StackingClassifier/Regressor |
| not supported | SVC/SVR (kernel SVMs), KNeighbors*, MLPClassifier/Regressor, IsolationForest, Gaussian processes, AdaBoost, Bagging, CalibratedClassifierCV, text vectorizers, string inputs | — | planned candidates: SVC/SVR, KNN, MLP, IsolationForest |

## XGBoost (`gbtree` booster)

| objective | status |
|---|---|
| `binary:logistic`, `multi:softprob` (sklearn and Booster API); `binary:logitraw`, `multi:softmax` (Booster API) | parity-tested |
| `reg:squarederror`, `reg:absoluteerror`, `count:poisson` | parity-tested |
| `reg:squaredlogerror`, `reg:pseudohubererror`, `reg:quantileerror`, `reg:logistic`, `reg:gamma`, `reg:tweedie` | implemented, not individually tested |
| early stopping (`best_iteration`) | parity-tested |
| missing values (`default_left`) | parity-tested |
| unsupported | `gblinear`, `dart`; categorical splits; vector-leaf / multi-target trees; ranking objectives |

## LightGBM

| objective | status |
|---|---|
| `binary`, `multiclass`, `regression`, `huber`, `poisson` | parity-tested (sklearn API; `binary`, `multiclass`, `regression` also via native `Booster`) |
| `multiclassova`, `cross_entropy`, `regression_l1`, `fair`, `quantile`, `mape`, `gamma`, `tweedie` | implemented, not individually tested |
| `average_output` (random-forest mode), `best_iteration` | implemented, not individually tested |
| missing values (`missing_type` NaN / None) | parity-tested |
| `zero_as_missing` (`missing_type` Zero) | exported only when exactly reproducible; otherwise refused |
| unsupported | categorical splits; linear trees; ranking objectives (exported as raw scores, not tested) |

## ONNX (default domain, opset 7+)

Parity-tested against `onnx.reference.ReferenceEvaluator`: MatMul, Gemm, Add, Sub,
BatchNormalization (inference), Relu, Tanh, Softmax, ArgMax, Transpose, Reshape, Unsqueeze,
Squeeze, Slice, Concat, ReduceMean, Clip, Greater, Where, Cast, Gelu.

Translated but not individually parity-tested against ONNX: Constant, Sigmoid, Exp, Log,
Sqrt, Abs, Neg, Reciprocal, Floor, Ceil, Erf, Softplus, Mish, Identity, IsNaN, IsInf, Not,
Div, Pow, Equal, Less, GreaterOrEqual, LessOrEqual, And, Or, Shape, Max, Min, Sum,
LogSoftmax, LeakyRelu, Elu, Selu, Flatten, Gather, ReduceSum/Max/Min/Prod, ArgMin, Dropout
(inference). Their MLE kernels are tested against the MLE reference implementation.

Not supported (the error names the node): Conv, pooling, RNN/LSTM/GRU, control flow
(If/Loop/Scan), TopK, the `ai.onnx.ml` domain, float16 tensors, `Reshape(allowzero=1)`,
`ArgMax(select_last_index=1)`.

## Platforms

| platform | build | tests |
|---|---|---|
| Windows x86-64, MSVC 2022, CPython 3.15 | verified | full suite + CTest pass |
| Windows x86-64, CPython 3.11 (clean venv, installed wheel; NumPy 2.4.6, XGBoost 3.2.0) | verified | full suite passes |
| Linux x86-64, GCC 15, CPython 3.14 (Ubuntu on WSL2; installed wheel; scikit-learn 1.10.0) | verified | full suite + CTest pass; native tests also pass under ASan/UBSan |
| Linux aarch64 (manylinux) | wheels built and tested by the release workflow | — |
| macOS x86-64 / arm64 | wheels built and tested by the release workflow | — |
| CPython 3.10, 3.12, 3.13 | wheels built and tested by the release workflow | — |

## Hardware acceleration

| capability | status |
|---|---|
| x86-64 AVX2 + FMA (runtime dispatch) | verified on the development machine |
| scalar fallback (any CPU) | verified on x86-64 via `force_scalar` |
| ARM NEON | not implemented (scalar kernels) |
| AVX-512 | detected, not used |
| CUDA, ROCm, Metal, Vulkan, DirectML, OpenVINO, NPUs | not implemented |
