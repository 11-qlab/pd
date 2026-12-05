#!/bin/bash
echo "=== Looking for QE/EPW binaries ==="
for bin in pw.x ph.x epw.x; do
    p=$(which $bin 2>/dev/null)
    if [ -z "$p" ]; then
        p=$(find /opt /usr /root -maxdepth 5 -name $bin -type f 2>/dev/null | head -1)
    fi
    if [ -n "$p" ]; then
        echo "  $bin -> $p"
        $p --version 2>&1 | head -1
    else
        echo "  $bin -> NOT FOUND"
    fi
done
echo ""
echo "=== Nb pseudopotential header ==="
head -20 pseudo/Nb.pbe-spn-kjpaw_psl.1.0.0.UPF
