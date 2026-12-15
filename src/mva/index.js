/**
 * Multivariate Analysis module exports
 *
 * Provide both the functional namespaces (pca, hca, lda, rda) and the
 * class-based PCA and LDA estimators. Import the classes and re-export them
 * together with the functional namespaces to ensure consumers can import
 * either the functional API or the class-based estimators.
 */

import * as pca from './pca.js';
import * as lda from './lda.js';
import * as rda from './rda.js';
import * as cancor from './cancor.js';
import * as cca from './cca.js';
import * as composition from './composition.js';
import * as pcoa from './pcoa.js';
import * as ca from './ca.js';
import * as nmds from './nmds.js';
import * as decostand from './decostand.js';

import PCA from './estimators/PCA.js';
import { LDA } from './estimators/LDA.js';
import RDA from './estimators/RDA.js';
import { CanCor } from './estimators/CanCor.js';
import { CCA } from './estimators/CCA.js';
import { PCoA } from './estimators/PCoA.js';
import { CA } from './estimators/CA.js';
import { NMDS } from './estimators/NMDS.js';
import { CompositionalOutlierDetector, CompositionalImputer } from './composition.js';

export {
  // Functional namespaces
  pca,
  lda,
  rda,
  cancor,
  cca,
  composition,
  pcoa,
  ca,
  nmds,
  decostand,

  // Class-based estimators
  PCA,
  LDA,
  RDA,
  CanCor,
  CCA,
  PCoA,
  CA,
  NMDS,
  CompositionalOutlierDetector,
  CompositionalImputer
};
