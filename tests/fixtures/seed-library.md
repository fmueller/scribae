---
title: A seed library for the night shift
lang: en
---

The reading room closes before the night shift ends. We leave seed envelopes
in the blue locker by the side entrance. A paper ledger tracks each variety.

Count packets, not individual seeds. Check the [ledger](https://example.org/seeds)
before filling the locker. The first delivery brought 12 packets of beans.

```python
for packet in packets:
    # Keep the variety on the label
    print(packet.variety)
```
