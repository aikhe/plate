import { addClipChecks } from './clips.js';
import { addCoverageChecks } from './coverage.js';
import { addDashChecks } from './dashes.js';
import { runChecks } from './harness.js';

addCoverageChecks();
addDashChecks();
addClipChecks();
await runChecks();
