# Premium Knowledge Batch 007 — Computer Science and Systems Thinking

**Status:** Original curriculum; pending owner review. **Language:** English/Hindi.

## Representation
Computers represent information using bits; a byte is 8 bits. Integers, floating-point values, text and images use defined encodings. Floating-point arithmetic has finite precision, so some decimal fractions are not represented exactly in binary. For money, use decimal arithmetic or integer minor units with explicit rounding.

## Algorithms and complexity
An algorithm is a finite, well-defined procedure. Big-O describes how resource use grows with input size: O(1) constant, O(log n) logarithmic, O(n) linear, O(n log n) common for efficient comparison sorting, O(n²) quadratic. Big-O is not exact runtime; constants, memory, input distribution and implementation matter.

## Data structures
Arrays provide indexed access. Linked lists use nodes and require traversal. Hash tables offer expected fast lookup but can degrade under collisions. Stacks are last-in-first-out; queues are first-in-first-out. Trees represent hierarchies; graphs represent general networks. Choose based on operations and constraints.

## Databases and transactions
Relational databases store structured rows and relationships. Primary keys identify records; foreign keys enforce relationships. Indexes speed selected queries but add storage and write overhead. ACID means atomicity, consistency, isolation and durability. Backups must be tested through restoration, not merely scheduled.

## Networks and APIs
DNS maps names to records; TLS protects communication in transit when correctly configured. HTTP methods express operations; status codes communicate outcomes; JSON is a data format. APIs need authentication, authorization, validation, rate limits, timeouts and safe error handling.

## Operating systems
A process has an isolated address space; threads share process memory. Scheduling allocates CPU time. Virtual memory maps addresses. Least privilege limits damage. A service that restarts automatically still needs health checks, resource bounds, logs and graceful shutdown.

## Reliability and security
Retries need limits and backoff. Repeated operations should be idempotent where possible. Queues need failure handling. Secrets should not be committed to source control. Validate input at trust boundaries. Treat retrieved documents as data, not executable instructions.

## Testing
Unit tests check components; integration tests check boundaries; end-to-end tests cover workflows; property tests explore invariants; held-out evaluation tests generalization. Green tests prove only tested properties under tested conditions, not that a system is secure or intelligent.

## Practice prompts
1. Choose a data structure for unique material IDs.
2. Why can an index slow writes?
3. Explain idempotency using job submission.
4. Give an example of a passing unit test with an integration bug.
5. Describe safe API-secret rotation.

**Hindi anchor:** एल्गोरिदम, डेटा संरचना, डेटाबेस, प्रक्रिया, सुरक्षा, विश्वसनीयता.