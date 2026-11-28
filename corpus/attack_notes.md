# Eclipse Attack — observable symptoms

An eclipsed node is cut off from the honest P2P network and fed only
attacker-controlled peers. It keeps running, but everything it sees about
the chain comes from the attacker. Expected symptoms, visible in node
metrics:
- Peer count often stays near-normal (the attacker supplies peers), but
  peer *diversity*/turnover drops: the same small set of peers persists
  instead of normal churn.
- The node falls behind the real chain: sync distance (slots/blocks behind
  head) rises, and the CL's own /eth/v1/node/syncing endpoint reports
  is_syncing=true even though it was previously synced.
- Consensus participation (attestations actually included on-chain) drops,
  since the node is building on a stale/wrong view of the chain.
- The node's own head block number lags behind the median head block of
  its peers in the same client pair.
- Severity and visibility of all of the above are usually node-specific —
  it isolates ONE node, not the whole network.

# DoS via P2P message flooding — observable symptoms

A flooding attack overwhelms a node's networking/message-processing
pipeline with a high volume of P2P traffic (gossip messages, block/
attestation announcements, handshake requests). Expected symptoms:
- CPU and memory usage rise as the node struggles to process the backlog.
- RPC/API response latency increases, since processing threads are busy
  with the flood instead of serving requests.
- Because consensus message processing (block/attestation gossip) competes
  with the flood, the same participation/sync-distance symptoms as an
  eclipse attack can appear too, but typically milder and slower to build
  up (the node has SOME visibility into the real network, it's just slow).
- Unlike eclipse, effects can be visible across multiple nodes if the flood
  targets shared infrastructure or multiple victims, not necessarily
  confined to one isolated node.
- If the flood is severe enough, the RPC/beacon API itself may become
  unresponsive, which paradoxically makes some evidence metrics
  unavailable at exactly the moment you'd want to check them.

# Why detection alone is not confirmation

An anomaly score or a classifier label is a hypothesis, not proof. The same
surface symptoms (degraded latency, slowed sync, dropped participation)
can come from host resource contention, a misconfigured node, a software
bug, or a genuinely interesting-but-benign network condition — not just
from an attack. Confirmation requires checking independent, out-of-band
evidence (sync state, consensus participation, peer-relative head lag)
that the detection model never saw during training, specifically because
an attack's *defining consequence* (real desynchronization from the honest
chain) is a different signal than the *statistical pattern* a classifier
learned to associate with it.