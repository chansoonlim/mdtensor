#!/usr/bin/env bash
# Extract the Linux x86-64 Clang opt runtime for //tests/... from the full image.
# Coverage, split DWARF, sanitizers and LLVM development files stay in the full image.
set -euo pipefail
export LC_ALL=C
root=$(realpath "$1")
out=$(realpath -m "$2")
resource=lib/clang/${3%%.*}
target=x86_64-unknown-linux-gnu
mkdir -p "$out"
cd "$root"

# Copy aliases and their targets together, preserving symlinks and hard links.
tools=(bin/clang{,++,-cpp,-${3%%.*}} bin/{lld,ld.lld}
       bin/llvm-{ar,ranlib,nm,objcopy,strip})
cp -a --parents "${tools[@]}" include/c++/v1 "$resource/include" "$out/"
if [[ -d include/$target/c++/v1 ]]; then
    cp -a --parents "include/$target/c++/v1" "$out/"
fi

# The pinned toolchain links these statically. Some releases use the target
# subdirectory, others put the same archives directly under lib/.
for archive in libc++.a libc++abi.a libunwind.a; do
    for path in "lib/$archive" "lib/$target/$archive"; do
        if [[ -f $path ]]; then
            cp -L --parents "$path" "$out/"
        fi
    done
    [[ -f $out/lib/$archive || -f $out/lib/$target/$archive ]]
done

# Keep compiler-rt builtins and startup objects in their original layout.
shopt -s nullglob
builtins=("$resource"/lib/*/libclang_rt.builtins*.a)
(( ${#builtins[@]} > 0 ))
cp -L --parents "${builtins[@]}" "$resource"/lib/*/clang_rt.crt*.o "$out/"

# Keep only the bundled DSOs actually loaded by these programs. The final
# image uses the same base for the system libraries. Preserve each SONAME.
for tool in "${tools[@]}"; do
    # A statically linked tool has no dynamic dependencies for ldd to list.
    dynamic=$(readelf -d "$tool")
    [[ $dynamic == *"(NEEDED)"* ]] || continue
    deps=$(ldd "$tool")
    if [[ $deps == *"not found"* ]]; then
        echo "Unresolved dependency of $tool" >&2
        exit 1
    fi
    while read -r path; do
        path=$(realpath -ms "$path")
        if [[ $path == "$root/"* ]]; then
            cp -L --parents "${path#"$root/"}" "$out/"
        fi
    done < <(awk '$2 == "=>" && $3 ~ /^\// {print $3}' <<< "$deps")
done
du -sh "$root" "$out"
