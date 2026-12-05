#!/bin/bash
echo "=== File sizes (what got produced?) ==="
ls -la tmp/nb.save/ 2>/dev/null | head -10
echo ""
ls -la *.epb* *.lambda* 2>/dev/null
echo ""

echo "=== 04_epw.out size ==="
wc -l 04_epw.out 2>/dev/null
echo ""

echo "=== 04_epw.out — last 60 lines ==="
tail -60 04_epw.out
echo ""

echo "=== Error keyword scan ==="
grep -iE "error|fatal|failed|not supported|unknown|not found|mismatch|abort" 04_epw.out | head -20
echo ""

echo "=== EPW startup block (did it parse input?) ==="
head -80 04_epw.out
