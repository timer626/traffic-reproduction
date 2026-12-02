# Creating and Fixing Train/Test Splits

## Why a Shared Split Is Needed

To compare RBLJAN and MH-Net on the same data, a single shared train/test split is used for each dataset. Splitting is performed on whole bidirectional flows rather than individual packets. This prevents packets from the same flow from appearing in both train and test, which could give the model an overly optimistic evaluation due to similar byte sequences.

Once created, the split is saved to files. The model data loaders do not perform another random split.

## Flow Construction

A flow is constructed from the original PCAP using the canonical five-tuple:

- source and destination IP addresses;
- source and destination ports;
- transport-layer protocol;
- original PCAP file.

The two directions of the same connection are combined into a single bidirectional flow. The original PCAP is included in the identifier so that identical endpoint pairs from different captures are not mixed together.

For each flow, a stable `flow_id` is computed as the SHA-256 hash of the class, PCAP name, canonical endpoint pairs, and protocol. The manifests contain the `flow_id`, class, original PCAP, and packet count.

## Packet Filtering and Masking

TCP/UDP packets with a payload and an IP packet length greater than 50 bytes are used. SYN/FIN packets and traffic on the service ports used in the original RBLJAN preprocessing are excluded.

IP addresses, checksum, identification, sequence/acknowledgement fields, and unknown ports are masked to reduce the model's dependence on a specific network configuration. Well-known ports are preserved. For ISCX-VPN, link type 101 is supported: raw IPv4 without an Ethernet header.

## Subset Selection and Train/Test Splitting

First, the specified fraction of flows is selected separately for each class using `random_state=41`. The selected flows within each class are then divided into 90% train and 10% test using the same `random_state=41`.

- **USTC-TFC:** 1% of flows — 3,176 train flows and 362 test flows.
- **ISCX-VPN:** 10% of flows — 1,062 train flows and 120 test flows.

The fraction is calculated based on the number of flows, not the number of packets. Because flow lengths vary, the percentage of packets may differ from the percentage of flows.

USTC-TFC contains significantly more data, so even 1% provides a sufficient number of examples. For ISCX-VPN, 10% was chosen because 1% would yield only 118 flows and would be insufficient for stable training and evaluation.

## Packet Count Limit

For RBLJAN, the original limit of no more than 200,000 packets per class is preserved. Selection is performed deterministically with seed 2022. This is a memory and training-time constraint; it does not change `flow_id` values or the train/test flow split.

For example, the ISCX VoIP training set originally contained 1,141,296 packets; after applying the limit, 200,000 remained. Consequently, the final packet fraction does not match the original flow fraction.

## Model Input Representations

- RBLJAN packet: a sequence of up to 1,500 bytes; the first 50 header bytes are zero-padded if necessary.
- RBLJAN-Flow: up to 10 packets per flow.
- MH-Net: up to 15 packets per flow, with 50 header bytes and 150 payload bytes per packet; 8-bit and 4-bit graphs are constructed.

The length limits correspond to the model architectures and do not affect whether a flow is assigned to train or test.

## Saved Artifacts

The following are saved for each dataset:

- `train.json` and `test.json` with flow manifests;
- `metadata.json` with the sampling fraction, test fraction, seed, classes, and splitting unit;
- fixed packet/flow pickle files for RBLJAN;
- fixed NPZ files and 8-bit/4-bit DGL graphs for MH-Net.

These files are the source of truth for all experiments. Retraining uses the saved data and does not depend on another random split. Seed 42 is used for model initialization and training, while seed 41 is used only for flow selection and splitting.

## Split Limitations

The split is reproducible and prevents flow overlap between train and test, but it is not considered fully representative of the entire original population.

- Class stratification is performed at the flow level. Class proportions at the packet level may differ because flow lengths vary.
- The 200,000-packet-per-class limit further changes the packet distribution. For example, in the current ISCX split, VoIP accounts for approximately 88.7% of training packets and approximately 41.9% of test packets, whereas its flow-level share is close to 47% in both splits.
- Some classes contain only 3–9 test flows, so the metrics may have high variance and depend on the specific split.
- Only one split is used. The robustness of the results to different seeds or GroupKFold is not evaluated.
- The best epoch is selected based on test metrics. Therefore, the test set effectively serves as a validation set, and the results cannot be regarded as an evaluation on a fully independent final held-out set.
- The results apply to the fixed subsets and should not be extrapolated to the entire original dataset or other network conditions without additional validation.
