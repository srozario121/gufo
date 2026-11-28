# d1-Omni-2B measurements

**No fork measurement exists yet.** Measure the port with the production
binary on gfx1151, one warm HTTP request per cell, without averaging requests.

As of October 30, 2026, upstream gufo reported for its own build at
`f1683b74`, with the Q8_0 backbone and an 8192-token context: 90.183 ms for a
150-token `set_size=1` text request, and 38.961 ms for the same questions
packed into 122 tokens. Those numbers are upstream's, for comparison only.

A `serve decision` process allocates its device memory outside another served
process's admission ledger; measure contention with a served text model.
