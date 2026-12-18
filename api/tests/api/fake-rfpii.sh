#!/bin/bash
# A fake rfpii for the API's tests. It answers `--version`, `inventory
# DIR --json`, `job JOB.yaml`, `verify PDF --manifest M ...` and `pages
# --published P --inputs I --out O ...` as the real binary does, as
# fake.conf (beside it) says:
#   FORMS     files the inventory counts (one form each, as KIND and
#             PAGES make them)
#   KIND      the files' kind (photo; pdf is a file of PAGES pages read
#             whole unless per_page says otherwise)
#   PAGES     pages in each file
#   INV_DELAY seconds the inventory takes
#   ZIPPED    1: the job keeps an original taken out of a zip in out/tmp
#   RELEASED  forms the job releases (the rest are held)
#   DELAY     seconds the job takes
#   EXIT      the job's exit code ("-": 0 if all were released, else 2)
#   TOKENS_IN, TOKENS_OUT   tokens the report says gemma4:31b used
#   NO_REPORT 1: the job writes no report
#   LIBRARY   1: the job's manifests describe KIEMS forms, as the library
#             reads them (form1: Garissa 34A, form2: Nairobi 34A, form3:
#             Nairobi 34B), with their PDFs' SHA-256
#   PAGES_FAIL  a manifest `pages` makes no pages for (form2.manifest.json)
DIR="$(cd "$(dirname "$0")" && pwd)"
FORMS=3
RELEASED=3
DELAY=0
EXIT=-
TOKENS_IN=1000
TOKENS_OUT=200
NO_REPORT=0
LIBRARY=0
PAGES_FAIL=
KIND=photo
PAGES=1
INV_DELAY=0
ZIPPED=0
[ -f "$DIR/fake.conf" ] && . "$DIR/fake.conf"

inventory() {
    sleep "$INV_DELAY"
    printf '{"schema":"rfpii/inventory/1","totals":{"files":%d,"pages":%d,"duplicates":0,"broken":0,"repaired":0},"files":[' "$FORMS" "$((FORMS * PAGES))"
    for i in $(seq 1 "$FORMS"); do
        [ "$i" -gt 1 ] && printf ','
        printf '{"path":"f%d.jpg","kind":"%s","pages":%d,"sha256":"%064d","group":"photo"}' "$i" "$KIND" "$PAGES" "$i"
    done
    printf ']}\n'
}

job() {
    local job_file="$1"
    local out
    out=$(sed -n 's/^outputs: *//p' "$job_file")
    echo $$ > "$DIR/job.pid"
    cp "$job_file" "$DIR/last-job.yaml"
    cp "$(dirname "$job_file")/controller.json" "$DIR/last-controller.json"
    ls "$(dirname "$job_file")/in" > "$DIR/last-inputs.txt"
    echo "fake rfpii job: $job_file"
    sleep "$DELAY"
    mkdir -p "$out/public" "$out/staging" "$out/review"
    if [ "$ZIPPED" = 1 ]; then
        mkdir -p "$out/tmp"
        printf '\xff\xd8\xff an original from a zip' > "$out/tmp/$(printf '%064d' 1).jpg"
    fi
    echo '{"id":"t1","recipient":{"host":"ollama.com","region":"foreign"}}' > "$out/staging/transfers.jsonl"
    echo '{"document":"held.jpg","reason":"no template matched"}' > "$out/review/held.json"
    if [ "$RELEASED" -gt 0 ]; then
        mkdir -p "$out/public/batches"
        for i in $(seq 1 "$RELEASED"); do
            echo "%PDF-1.4 fake form $i" > "$out/public/form$i.pdf"
            if [ "$LIBRARY" = 1 ]; then
                manifest "$i" "$(sha256sum "$out/public/form$i.pdf" | cut -d' ' -f1)" > "$out/public/form$i.manifest.json"
            else
                echo "{\"form\": $i}" > "$out/public/form$i.manifest.json"
            fi
        done
        echo '{"entry": 0}' > "$out/public/ledger.jsonl"
        echo 'PUBLIC KEY' > "$out/public/signing_key.pub.pem"
        cp "$out/staging/transfers.jsonl" "$out/public/transfers.jsonl"
        echo '{"merkle_root":"ab"}' > "$out/public/batches/batch-1.json"
    fi
    local held=$((FORMS - RELEASED))
    if [ "$NO_REPORT" != 1 ]; then
        cat > "$out/report.json" <<EOF
{"schema":"rfpii/job-report/1","plan":{"documents":$FORMS},"groups":[{"id":"photo","documents":$FORMS,"published":$FORMS,"held":$held,"released":$RELEASED}],"held":{"documents":$held},"model_usage":[{"host":"ollama.com","model":"gemma4:31b","requests":4,"input_tokens":$TOKENS_IN,"output_tokens":$TOKENS_OUT}]}
EOF
        echo "# Redaction job: report" > "$out/report.md"
    fi
    if [ "$EXIT" = "-" ]; then
        [ "$held" -gt 0 ] && exit 2
        exit 0
    fi
    echo "error: the fake was told to fail" >&2
    exit "$EXIT"
}

# A manifest as the library reads it: form $1, its PDF's SHA-256 $2.
manifest() {
    local out="\"output\":{\"file\":\"form$1.pdf\",\"pdf_sha256\":\"$2\"}"
    case "$1" in
        1) echo "{\"source\":{\"name\":\"1_34A_007032013800101_KIEMS1_20220809_174201.jpg\",\"path\":\"f1.jpg\",\"sha256\":\"aa01\",\"form\":\"34A\",
\"kiems\":{\"election_type\":\"presidential\",\"form\":\"34A\",\"station\":\"007032013800101\",\"captured_at\":\"2022-08-09T17:42:01\",
\"county\":\"007\",\"constituency\":\"032\",\"ward\":\"0138\"}},$out,
\"pages\":[{\"masks\":[{\"zone\":\"agent_signatures\",\"mode\":\"signature\"},{\"zone\":\"agent_id\",\"mode\":\"partial\"},{\"zone\":\"agent_phone\",\"mode\":\"partial\"}]}]}" ;;
        2) echo "{\"source\":{\"name\":\"1_34A_047288137500202_KIEMS2_20220809_181000.jpg\",\"path\":\"f2.jpg\",\"sha256\":\"aa02\",\"form\":\"34A\",
\"kiems\":{\"election_type\":\"presidential\",\"form\":\"34A\",\"station\":\"047288137500202\",\"captured_at\":\"2022-08-09T18:10:00\",
\"county\":\"047\",\"constituency\":\"288\",\"ward\":\"1375\"}},$out,
\"pages\":[{\"masks\":[{\"zone\":\"ro_signature\",\"mode\":\"signature\"}]}]}" ;;
        *) echo "{\"source\":{\"name\":\"form34b_$1.pdf\",\"path\":\"f$1.jpg\",\"sha256\":\"aa0$1\",\"form\":\"34B\",
\"qr_fields\":{\"election\":\"PRESIDENTIAL\",\"year\":\"2022\",\"county\":\"47\",\"constituency\":\"288\",\"form\":\"34B\"}},$out,\"pages\":[{}]}" ;;
    esac
}

pages() {
    # pages --published P --inputs I --out O --width W
    local pub="$3" inputs="$5" out="$7"
    echo "$@" > "$DIR/last-pages.txt"
    ls "$inputs" > "$DIR/last-pages-inputs.txt"
    mkdir -p "$out"
    printf '{"schema":"rfpii/pages/1","forms":['
    local i=0 failed=0 m d k f
    for m in $(cd "$pub" && ls -- *.manifest.json | sort); do
        i=$((i + 1))
        d=$(printf '%05d' "$i")
        [ "$i" -gt 1 ] && printf ','
        if [ "$m" = "$PAGES_FAIL" ]; then
            printf '{"manifest":"%s","error":"no file of the inputs is the original"}' "$m"
            failed=$((failed + 1))
            continue
        fi
        for k in original redacted; do
            mkdir -p "$out/$d/$k"
            for f in p001 t001; do
                printf '\xff\xd8\xff fake %s %s %s' "$k" "$f" "$m" > "$out/$d/$k/$f.jpg"
            done
        done
        printf '{"manifest":"%s","dir":"%s","source":"f%d.jpg","source_page":null,' "$m" "$d" "$i"
        printf '"original":[{"page":1,"width":1400,"height":1980,"thumb_width":200,"thumb_height":283}],'
        printf '"redacted":[{"page":1,"width":1400,"height":1980,"thumb_width":200,"thumb_height":283}]}'
    done
    printf '],"failed":%d}\n' "$failed"
    [ "$failed" = 0 ] || exit 1
}

verify() {
    # verify PDF --manifest M [...]
    local manifest="$4"
    echo "$@" > "$DIR/last-verify.txt"
    if grep -q '"ok"' "$manifest"; then
        echo "PASS  manifest signature valid"
        echo "PASS  redacted PDF matches the manifest's SHA-256"
        echo "note  the PDF is not digitally signed"
        echo "RESULT: VERIFIED - only the listed blocks were blacked out; nothing else changed"
        exit 0
    fi
    echo "PASS  manifest signature valid"
    echo "FAIL  redacted PDF matches the manifest's SHA-256"
    echo "RESULT: NOT VERIFIED"
    exit 1
}

case "$1" in
    --version) echo "rfpii 0.3.0 (fake)" ;;
    inventory) inventory ;;
    job) job "$2" ;;
    verify) verify "$@" ;;
    pages) pages "$@" ;;
    *) echo "fake rfpii: unknown command $1" >&2; exit 1 ;;
esac
