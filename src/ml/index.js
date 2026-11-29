/**
 * Machine Learning module exports
 */

import * as kmeans from "./kmeans.js";
import * as dbscan from "./dbscan.js";
import * as hdbscan from "./hdbscan.js";
import * as hca from "./hca.js";
import * as polynomial from "./polynomial.js";
import * as silhouette from "./silhouette.js";
import * as validation from "./validation.js";
import * as preprocessing from "./preprocessing.js";
import * as metrics from "./metrics.js";
import * as distances from "./distances.js";
import * as criteria from "./criteria.js";
import * as utils from "./utils.js";
import * as interpret from "./interpret.js";
import * as explain from "./explain.js";
import * as loss from "./loss.js";
import * as tuning from "./tuning.js";
import { GridSearchCV, Pipeline } from "./pipeline.js";
import { Recipe, recipe } from "./recipe.js";
import { BranchPipeline } from "../pipeline/BranchPipeline.js";

// Imputation (missing data handling)
import {
  SimpleImputer,
  KNNImputer,
  IterativeImputer,
  simpleImpute,
  knnImpute,
  iterativeImpute,
} from "./impute.js";

// Outlier detection
import {
  IsolationForest,
  LocalOutlierFactor,
  MahalanobisDistance,
  isolationForest,
  localOutlierFactor,
  mahalanobisDistance,
} from "./outliers.js";

// Class-based estimators (scikit-like)
import { KMeans } from "./estimators/KMeans.js";
import { DBSCAN } from "./estimators/DBSCAN.js";
import { HDBSCAN } from "./estimators/HDBSCAN.js";
import { HCA } from "./estimators/HCA.js";
import { ConsensusCluster } from "../clustering/ConsensusCluster.js";
import { KNNClassifier, KNNRegressor } from "./estimators/KNN.js";
import {
  DecisionTreeClassifier,
  DecisionTreeRegressor,
} from "./estimators/DecisionTree.js";
import {
  RandomForestClassifier,
  RandomForestRegressor,
} from "./estimators/RandomForest.js";
import {
  GradientBoostingClassifier,
  GradientBoostingRegressor,
} from "./estimators/GradientBoosting.js";
import { GAMClassifier, GAMRegressor } from "./estimators/GAM.js";
import { PolynomialRegressor } from "./estimators/PolynomialRegressor.js";
import { MLPRegressor } from "./estimators/MLPRegressor.js";
import { GaussianProcessRegressor } from "./estimators/GaussianProcessRegressor.js";

// Kernels for Gaussian Processes
import {
  Kernel,
  RBF,
  Periodic,
  RationalQuadratic,
  ConstantKernel,
  SumKernel,
  Matern,
  DotProduct,
  WhiteKernel,
} from "./kernels/index.js";

export {
  // Clustering algorithms
  DBSCAN,
  dbscan,
  ConsensusCluster,
  BranchPipeline,
  DecisionTreeClassifier,
  DecisionTreeRegressor,
  GAMClassifier,
  GAMRegressor,
  // Gradient Boosting
  GradientBoostingClassifier,
  GradientBoostingRegressor,
  // Gaussian Process
  GaussianProcessRegressor,
  Kernel,
  RBF,
  Periodic,
  RationalQuadratic,
  ConstantKernel,
  SumKernel,
  Matern,
  DotProduct,
  WhiteKernel,
  GridSearchCV,
  HCA,
  HDBSCAN,
  hdbscan,
  hca,
  // Imputation (missing data)
  SimpleImputer,
  KNNImputer,
  IterativeImputer,
  simpleImpute,
  knnImpute,
  iterativeImpute,
  // Outlier detection
  IsolationForest,
  LocalOutlierFactor,
  MahalanobisDistance,
  isolationForest,
  localOutlierFactor,
  mahalanobisDistance,
  // Model interpretation
  interpret,
  // SHAP explanations (Kernel / Tree / Permutation + plotting helpers)
  explain,
  KMeans,
  // K-means clustering (functional and class-based)
  kmeans,
  KNNClassifier,
  KNNRegressor,
  // Loss functions
  loss,
  // Metrics
  metrics,
  // Distance metrics
  distances,
  // Impurity criteria
  criteria,
  // Multilayer perceptron, on @tangent.to/nn
  MLPRegressor,
  // Pipeline
  Pipeline,
  // Polynomial regression
  polynomial,
  PolynomialRegressor,
  // Preprocessing
  preprocessing,
  RandomForestClassifier,
  RandomForestRegressor,
  Recipe,
  // Recipe pattern for inspectable preprocessing
  recipe,
  // Silhouette analysis utilities
  silhouette,
  // Hyperparameter tuning
  tuning,
  // Utilities
  utils,
  // Validation utilities
  validation,
};
