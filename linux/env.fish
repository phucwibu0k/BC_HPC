# Load the optional MPI/CUDA tools in the current Fish session.
set -l hpc_tools "$HOME/.local/share/bc-hpc-tools"
set -l hpc_compiler "$HOME/.local/share/bc-hpc-compiler/bin/x86_64-conda-linux-gnu-g++"

fish_add_path --path --move "$hpc_tools/bin"
if test -x "$hpc_tools/nvidia/cu13/bin/nvcc"
    set -gx CUDACXX "$hpc_tools/nvidia/cu13/bin/nvcc"
    if test -x "$hpc_compiler"
        set -gx CUDAHOSTCXX "$hpc_compiler"
    end
end
