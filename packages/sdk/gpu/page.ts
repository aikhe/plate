import { addCoverageChecks } from './coverage.js';
import { runChecks } from './harness.js';

addCoverageChecks();
await runChecks();
