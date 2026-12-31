/**
 *  @file src_stub/lib.hpp
 *  @author Ash Vardanian
 *  @date October 17, 2026
 *  @brief Machinery every stand-in verb shares: outcomes, the calls holding executors, arenas,
 *      dtypes, progress, and the deterministic numbers the encoders write.
 *
 *  Nothing here is part of the C ABI. The stand-in answers every verb of the @c c/uform headers
 *  with the C++ standard library alone, so a binding suite links and runs in seconds against the
 *  interface instead of waiting on a build of the engine. Its executors start no threads, so they
 *  behave as the engine's caller-inclusive ones: every call, deferred too, runs on its caller and
 *  is final when it returns, and a call finding another one holding its executor is refused.
 */
#ifndef UNUM_UFORM_STUB_LIB_HPP
#define UNUM_UFORM_STUB_LIB_HPP

#include <cstddef> // `std::byte`, `std::size_t`
#include <cstdint> // `std::uint64_t`
#include <cstring> // `std::memcpy`

#include <array>            // `std::array` - a token's position as bytes
#include <bit>              // `std::bit_cast`
#include <concepts>         // `std::same_as`
#include <initializer_list> // `std::initializer_list`
#include <memory>           // `std::unique_ptr`
#include <new>              // `std::nothrow`
#include <string_view>      // `std::string_view`
#include <type_traits>      // `std::is_pointer_v`, `std::remove_pointer_t`, `std::underlying_type_t`
#include <utility>          // `std::move`
#include <variant>          // `std::variant`
#include <vector>           // `std::vector`

#include <uform_features.h> // `encoder_dtype_compiled` - generated from `cmake/uform_features.cmake`

#include <forkunion.hpp> // `fu::standard_atomic_ref`, `fu::standard_yield_t`, `fu::lifetime_t` - the serial class's verbs

#include "uform/uform.h" // every argument structure a call copies

/** What @c uform_executor_t owns: no threads, as each call runs on its caller. */
struct uform_executor_handle_t {

    /** Closed by @c uform_executor_close , after which its calls and new arenas refuse. */
    ashvardanian::forkunion::lifetime_t lifetime;

    /** The ceiling on the scratch of one call, zero for none. */
    std::size_t scratch_limit = 0;
};

/** What @c uform_arena_t owns: one host buffer, rewound by every call and grown to
 *  a high-water mark. */
struct uform_arena_handle_t {
    std::unique_ptr<std::byte[]> memory;
    std::size_t capacity = 0;

    /** The outcome of the call holding the arena, null while free; read and written under
     *  the running calls' lock. */
    uform_outcome_t const* holder = nullptr;

    /** Holds on the outputs, which refuse every call naming the arena and its close; read and
     *  written under the running calls' lock. */
    std::uint32_t holds = 0;

    /** Calls that rewound the arena, each advancing it once before writing, through
     *  @c serial_atomic_ref . */
    std::uint64_t generation = 0;

    /** Closed by @c uform_arena_close , after which calls naming the arena refuse. */
    ashvardanian::forkunion::lifetime_t lifetime;
};

/** What @c uform_model_t owns: the geometry a checkpoint would hold, and the bytes it
 *  was read from. */
struct uform_model_handle_t {
    uform_dtype_t quantization = uform_dtype_bf16_k;
    std::size_t memory_usage = 0;

    /** Closed by @c uform_model_close , after which calls naming the model refuse. */
    ashvardanian::forkunion::lifetime_t lifetime;
};

/** A mesh no stand-in can bootstrap, declared so its close and free stay callable. */
struct uform_mesh_handle_t {};

/** A trainer no stand-in can create, declared so its close and free stay callable. */
struct uform_trainer_handle_t {

    /** Closed by @c uform_trainer_close , after which calls naming the trainer refuse. */
    ashvardanian::forkunion::lifetime_t lifetime;
};

namespace unum::uform {

namespace fu = ashvardanian::forkunion;

/** The serial class's verbs, as the engine maps @c cpu_class_t::serial_k, the stub's only class. */
template <typename value_type_>
using serial_atomic_ref = fu::standard_atomic_ref<value_type_>;
using serial_waiter_t = fu::standard_yield_t;

/** Scalars per embedding row every stand-in model reports. */
inline constexpr std::size_t dimensions_k = 64;

/** Tokens one item spans before truncation, in every modality. */
inline constexpr std::size_t context_k = 512;

/** Bytes of an encoded file one token covers. */
inline constexpr std::size_t file_token_bytes_k = 16;

/** Pixels along the side of the square patch one token covers. */
inline constexpr std::size_t patch_side_k = 8;

/** Samples of a decoded recording one token covers. */
inline constexpr std::size_t chunk_samples_k = 256;

/** The copied arguments of every verb that names an executor and a completion. */
using call_arguments_t = std::variant<                                                            //
    uform_model_load_ram_t, uform_model_load_ram_buffer_t, uform_model_load_vram_t,               //
    uform_model_load_vram_buffer_t, uform_model_describe_t,                                       //
    uform_text_encode_t, uform_image_encode_t, uform_image_encode_pixels_t, uform_video_encode_t, //
    uform_audio_encode_t, uform_audio_encode_samples_t, uform_text_choose_t,                      //
    uform_mesh_bootstrap_t, uform_trainer_init_vram_t, uform_trainer_step_t, uform_trainer_save_t>;

/** The run read as text: a path or a spelling. */
inline std::string_view as_text(uform_bytes_view_t bytes) {
    return {static_cast<char const*>(static_cast<void const*>(bytes.data)), bytes.length};
}

/** Whether @p name spells @p spelling exactly, with no terminator assumed on either side. */
inline bool named(uform_bytes_view_t name, std::string_view spelling) { return as_text(name) == spelling; }

/** Writes to @p output the one of @p values that @p spell spells as @p name, or fails with
 *  @c uform_status_invalid_argument_k and writes nothing. */
template <typename value_type_>
uform_status_t read_name(uform_bytes_view_t name, std::initializer_list<value_type_> values,
                         char const* (*spell)(value_type_), value_type_* output) {
    if (!output) return uform_status_invalid_argument_k;
    for (value_type_ const value : values)
        if (named(name, spell(value))) return *output = value, uform_status_success_k;
    return uform_status_invalid_argument_k;
}

/** Marks @p outcome deferred, every verb's first act, so a waiter never reads a stale status. */
inline void propagate_deferred(uform_outcome_t* outcome) {
    if (outcome)
        serial_atomic_ref<uform_status_t> {outcome->status}.store(uform_status_deferred_k, std::memory_order_relaxed);
}

/** The one final write to @p outcome: the message, then the status with release ordering, which
 *  every waiter acquires. The message is null exactly on success. */
inline void propagate_error(uform_status_t status, uform_outcome_t* outcome, char const* message) {
    if (!outcome) return;
    outcome->message = status == uform_status_success_k ? nullptr : message;
    serial_atomic_ref<uform_status_t> {outcome->status}.store(status, std::memory_order_release);
}

/** Lets go of @p arena if the call whose outcome is @p call holds it. */
void release_arena(uform_arena_t arena, uform_outcome_t const* call);

/**
 *  @brief A verb's outcome while it runs: deferred from construction, and published once at
 *      destruction with whatever its guards recorded, success when none did.
 *
 *  Every verb declares it first, so it unwinds last: the arena it was given is let go before the
 *  final status lets a waiter free or reuse what the call named.
 */
class deferred_outcome_t {
    uform_outcome_t* published_;
    uform_arena_t arena_;
    uform_outcome_t recorded_ {uform_status_success_k, nullptr};

  public:
    explicit deferred_outcome_t(uform_outcome_t* published, uform_arena_t arena = nullptr) noexcept
        : published_(published), arena_(arena) {
        propagate_deferred(published_);
    }
    ~deferred_outcome_t() noexcept {
        if (arena_) release_arena(arena_, published_);
        propagate_error(recorded_.status, published_, recorded_.message);
    }
    deferred_outcome_t(deferred_outcome_t const&) = delete;
    deferred_outcome_t& operator=(deferred_outcome_t const&) = delete;

    /** The private record every guard writes into, so a verb passes this wherever
     *  an outcome goes. */
    operator uform_outcome_t*() noexcept { return &recorded_; }
};

/** Records @p status when @p is_wrong, answering whether it did, so a caller reads
 *  `if (reject_if(...)) return;`. */
inline bool reject_if(bool is_wrong, uform_status_t status, char const* message, uform_outcome_t* outcome) {
    if (!is_wrong) return false;
    propagate_error(status, outcome, message);
    return true;
}

/** Any enumeration, scoped or not. */
template <typename enum_type_>
concept an_enumeration = std::is_enum_v<enum_type_>;

/** @p value as its C caller stored it, which may lie outside the C++ enum's range. */
template <an_enumeration enum_type_>
constexpr std::underlying_type_t<enum_type_> stored_enum_value(enum_type_ const& value) noexcept {
    return std::bit_cast<std::underlying_type_t<enum_type_>>(value);
}

/** The spelling @c uform_cpu_class_name answers for @p cpu_class . */
char const* cpu_class_name(uform_cpu_class_t const& cpu_class);

/** A call running on its caller's thread, holding its executor if it named one. */
struct call_t {

    /** The executor the call holds while it runs, null for a call without one. */
    uform_executor_handle_t const* held_executor;

    /** The thread running the call, whose progress handlers may not wait for it. */
    std::uint64_t thread;

    /** A copy of the arguments with a null executor, so running them goes straight to
     *  the verb's body. */
    call_arguments_t arguments;
    void (*verb)(void*);

    /** The call's outcome, its executor, and every model, arena, mesh and trainer it names: the
     *  addresses a wait or a free looks for before it returns. */
    std::vector<void const*> handles;
};

/** Runs @p call on the calling thread, listed while it runs so a free of a handle it names waits,
 *  or finishes @p outcome contended while another call holds its executor. */
void run_holding(call_t call, uform_outcome_t* outcome);

/** The scratch ceiling of the executor the call whose outcome is @p call holds, zero for none. */
std::size_t scratch_limit_of(uform_outcome_t const* call);

/** Whether the call whose outcome is @p call is listed as running. */
bool is_running(uform_outcome_t const* call);

/** Returns once no running call names @p handle. */
void wait_for_calls_using(void const* handle);

/** Holds @p arena for the call whose outcome is @p call, answering whether that call holds it now;
 *  no call holds it while its outputs are held, and a null arena is left for the verb. */
bool hold_arena(uform_arena_t arena, uform_outcome_t const* call);

/** Arguments naming a model, an arena, a mesh or a trainer, each a handle the call may hold. */
template <typename arguments_type_>
concept a_model_naming_call = requires(arguments_type_ const& arguments) { arguments.model; };
template <typename arguments_type_>
concept an_arena_naming_call = requires(arguments_type_ const& arguments) { arguments.arena; };
template <typename arguments_type_>
concept a_mesh_naming_call = requires(arguments_type_ const& arguments) { arguments.mesh; };
template <typename arguments_type_>
concept a_trainer_naming_call = requires(arguments_type_ const& arguments) { arguments.trainer; };

/** Whether @p handle , a model or a trainer, is null or closed, so a call naming it is refused; the
 *  stand-in lists its running calls rather than entering their handles' lifetimes. */
template <typename handle_type_>
bool missing(handle_type_* handle) {
    return !handle || handle->lifetime.template closed<serial_atomic_ref>();
}

/** Nulls or zeroes every output @p call names, so a call refused or failing leaves none. */
inline void clear_outputs(uform_text_encode_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_image_encode_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_image_encode_pixels_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_video_encode_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_audio_encode_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_audio_encode_samples_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.states) *call.states = {};
    if (call.token_vectors) *call.token_vectors = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_text_choose_t& call) {
    if (call.probabilities) *call.probabilities = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_model_load_ram_t& call) {
    if (call.model) *call.model = {};
}
inline void clear_outputs(uform_model_load_ram_buffer_t& call) {
    if (call.model) *call.model = {};
}
inline void clear_outputs(uform_model_load_vram_t& call) {
    if (call.model) *call.model = {};
}
inline void clear_outputs(uform_model_load_vram_buffer_t& call) {
    if (call.model) *call.model = {};
}
inline void clear_outputs(uform_model_describe_t& call) {
    if (call.description) *call.description = {};
}
inline void clear_outputs(uform_trainer_init_vram_t& call) {
    if (call.trainer) *call.trainer = {};
}
inline void clear_outputs(uform_trainer_step_t& call) {
    if (call.embeddings) *call.embeddings = {};
    if (call.stats) *call.stats = {};
}
inline void clear_outputs(uform_mesh_bootstrap_t& call) {
    if (call.mesh) *call.mesh = {};
}
inline void clear_outputs(uform_mesh_describe_t& call) {
    if (call.description) *call.description = {};
}

/** A call with outputs, cleared before anything can refuse the call. */
template <typename call_type_>
concept a_call_clearing_outputs = requires(call_type_& call) { clear_outputs(call); };

/** The arguments of a verb that takes an executor. */
template <typename call_type_>
concept a_routed_call = requires(call_type_& call) {
    { call.executor } -> std::same_as<uform_executor_t&>;
    { call.outcome } -> std::same_as<uform_outcome_t*&>;
    { call.completion } -> std::same_as<uform_completion_t&>;
};

/** Refuses a @p completion the enum never names. */
inline bool reject_completion(uform_completion_t const& completion, uform_outcome_t* outcome) {
    auto const stored = stored_enum_value(completion);
    return reject_if(stored != uform_completion_blocking_k && stored != uform_completion_deferred_k,
                     uform_status_invalid_argument_k, "The completion names no value", outcome);
}

/** Collects @c call_t::handles from a verb's @p arguments, skipping the outputs, which name
 *  no handle yet. */
template <typename arguments_>
std::vector<void const*> handles_used_by(arguments_ const& arguments) {
    std::vector<void const*> handles {arguments.outcome, arguments.executor};
    auto const add = [&](auto handle) {
        if constexpr (!std::is_pointer_v<std::remove_pointer_t<decltype(handle)>>) handles.push_back(handle);
    };
    if constexpr (a_model_naming_call<arguments_>) add(arguments.model);
    if constexpr (an_arena_naming_call<arguments_>) add(arguments.arena);
    if constexpr (a_mesh_naming_call<arguments_>) add(arguments.mesh);
    if constexpr (a_trainer_naming_call<arguments_>) add(arguments.trainer);
    return handles;
}

/**
 *  @brief Every verb's first act, clearing its outputs and refusing an unknown completion.
 *
 *  The call is copied without its executor, listed as running so a close or free of a handle it
 *  names waits, and run on the calling thread whatever its completion, as a caller-inclusive
 *  executor of the engine runs it. Answers false only inside that run, which tells the verb's body
 *  to go on.
 */
template <auto verb_, a_routed_call arguments_>
bool through_executor(arguments_* arguments) {
    if constexpr (a_call_clearing_outputs<arguments_>) clear_outputs(*arguments);
    if (reject_completion(arguments->completion, arguments->outcome)) return true;
    uform_executor_handle_t* const executor = arguments->executor;
    if (!executor && is_running(arguments->outcome)) return false;
    if (executor && executor->lifetime.closed<serial_atomic_ref>()) {
        propagate_error(uform_status_uninitialized_k, arguments->outcome, "The executor was closed");
        return true;
    }
    arguments_ copy = *arguments;
    copy.executor = nullptr;
    call_t call {executor, fu::current_thread_id(), copy, [](void* erased) { verb_(static_cast<arguments_*>(erased)); },
                 handles_used_by(*arguments)};
    run_holding(std::move(call), arguments->outcome);
    return true;
}

/** Claims @p arena for the call whose outcome is @p call, refusing a null arena, one another call
 *  holds, and any of @p inputs inside the memory the call rewinds, then advances its generation. */
inline uform_arena_handle_t* claim_arena(uform_arena_t arena, uform_outcome_t const* call,
                                         std::initializer_list<void const*> inputs, uform_outcome_t* outcome) {
    if (reject_if(!arena, uform_status_uninitialized_k, "The arena must not be null", outcome)) return nullptr;
    if (reject_if(arena->lifetime.closed<serial_atomic_ref>(), uform_status_uninitialized_k, "The arena was closed",
                  outcome))
        return nullptr;
    if (reject_if(!hold_arena(arena, call), uform_status_contended_k,
                  "The arena serves another call, or its outputs are held", outcome))
        return nullptr;
    std::byte const* const begin = arena->memory.get();
    for (void const* input : inputs) {
        std::byte const* const at = static_cast<std::byte const*>(input);
        if (reject_if(at && begin && at >= begin && at < begin + arena->capacity, uform_status_invalid_argument_k,
                      "An input lies inside the arena it rewinds", outcome))
            return nullptr;
    }
    serial_atomic_ref<std::uint64_t> {arena->generation}.fetch_add(1, std::memory_order_relaxed);
    return arena;
}

/** Rewinds a claimed @p arena and hands out its first @p bytes, growing it when they outsize its
 *  high-water mark; null once @p outcome records why not. */
inline void* rewind(uform_arena_handle_t& arena, std::size_t bytes, uform_outcome_t* outcome) {
    if (bytes <= arena.capacity && arena.memory) return arena.memory.get();
    std::unique_ptr<std::byte[]> grown(new (std::nothrow) std::byte[bytes ? bytes : 1]);
    if (reject_if(!grown, uform_status_out_of_memory_k, "Failed to allocate the outputs", outcome)) return nullptr;
    arena.memory = std::move(grown);
    arena.capacity = bytes;
    return arena.memory.get();
}

/** The quotient of @p value by @p divisor, rounded up. */
inline std::size_t divide_round_up(std::size_t value, std::size_t divisor) noexcept {
    return value / divisor + (value % divisor != 0);
}

/** Whether @p dtype is one the C enum names; a value outside it is an invalid argument, while a
 *  named one a verb cannot take is unsupported. */
inline bool names_dtype(uform_dtype_t const& dtype) {
    constexpr uform_dtype_t dtypes_k[] {
        uform_dtype_unknown_k, uform_dtype_f64_k,  uform_dtype_f32_k,  uform_dtype_bf16_k, uform_dtype_f16_k,
        uform_dtype_e5m2_k,    uform_dtype_e4m3_k, uform_dtype_e3m2_k, uform_dtype_e2m3_k, uform_dtype_i8_k,
        uform_dtype_i4x2_k,    uform_dtype_i32_k,  uform_dtype_u8_k,   uform_dtype_u4x2_k, uform_dtype_u1x8_k};
    for (uform_dtype_t const named : dtypes_k)
        if (stored_enum_value(named) == stored_enum_value(dtype)) return true;
    return false;
}

/** The stored width of one output value, zero for a dtype the stand-in does not write. */
inline std::size_t output_dtype_bytes(uform_dtype_t dtype) {
    switch (dtype) {
    case uform_dtype_f32_k: return 4;
    case uform_dtype_bf16_k: return 2;
    case uform_dtype_f16_k: return 2;
    default: return 0;
    }
}

/** Narrows to the high half of an IEEE single, rounding half to even and keeping a NaN a NaN. */
inline std::uint16_t to_bf16(float value) {
    std::uint32_t const bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu)) return (bits >> 16) | 0x0040u;
    return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

/** Narrows to IEEE half precision by truncation, flushing what falls below the normal
 *  range to zero. */
inline std::uint16_t to_f16(float value) {
    std::uint32_t const bits = std::bit_cast<std::uint32_t>(value);
    std::uint32_t const sign = (bits >> 16) & 0x8000u;
    int const exponent = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t const mantissa = (bits >> 13) & 0x3FFu;
    if (exponent <= 0) return static_cast<std::uint16_t>(sign);
    if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10) | mantissa);
}

/** Writes @p value as the @p position -th element of a row of @p dtype, which
 *  @c output_dtype_bytes admits. */
inline void write_value(std::byte* row, uform_dtype_t dtype, std::size_t position, float value) {
    std::uint16_t const half = dtype == uform_dtype_bf16_k ? to_bf16(value) : to_f16(value);
    if (dtype == uform_dtype_f32_k) std::memcpy(row + position * sizeof(value), &value, sizeof(value));
    else std::memcpy(row + position * sizeof(half), &half, sizeof(half));
}

/** Continues a 64-bit FNV-1a hash over @p bytes from @p hash. */
inline std::uint64_t fnv1a(std::byte const* bytes, std::size_t length,
                           std::uint64_t hash = 0xCBF29CE484222325ull) noexcept {
    for (std::size_t position = 0; position != length; ++position)
        hash = (hash ^ static_cast<std::uint64_t>(bytes[position])) * 0x100000001B3ull;
    return hash;
}

/** Fills one row of @c dimensions_k with xorshift draws in [-1, 1) seeded by @p seed. */
inline void write_row(std::byte* row, uform_dtype_t dtype, std::uint64_t seed) {
    std::uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ull;
    for (std::size_t position = 0; position != dimensions_k; ++position) {
        state ^= state << 13, state ^= state >> 7, state ^= state << 17;
        float const unit = static_cast<float>(state >> 40) * (1.0f / 16777216.0f);
        write_value(row, dtype, position, unit * 2.0f - 1.0f);
    }
}

/** Fills @p tokens consecutive rows of @p row_bytes from @p rows, one per token position, each
 *  seeded by the position hashed on from the item's @p seed. */
inline void write_token_rows(std::byte* rows, std::size_t row_bytes, std::size_t tokens, uform_dtype_t dtype,
                             std::uint64_t seed) {
    for (std::size_t token = 0; token != tokens; ++token) {
        std::array<std::byte, sizeof(std::uint64_t)> const position =
            std::bit_cast<std::array<std::byte, sizeof(std::uint64_t)>>(std::uint64_t {token});
        write_row(rows + token * row_bytes, dtype, fnv1a(position.data(), position.size(), seed));
    }
}

/** How a batch verb splits its items for its handler: @c steps nearly equal slices, reported after
 *  each, or one silent slice without a handler. */
struct progress_ticks_t {
    uform_progress_t progress;
    std::size_t count;

    /** Slices the call runs in, never more than its items, and one for an empty call. */
    std::size_t slices() const noexcept {
        if (!progress.callback) return 1;
        std::size_t const steps = progress.steps ? progress.steps : 10;
        return count == 0 ? 1 : (steps < count ? steps : count);
    }

    /** One past the last item of @p slice. */
    std::size_t end_of(std::size_t slice) const noexcept { return count * (slice + 1) / slices(); }

    /** Reports @p completed items, answering whether the handler lets the call continue. */
    bool carry_on(std::size_t completed) const {
        return !progress.callback || progress.callback(completed, count, progress.state) == uform_continue_k;
    }
};

} // namespace unum::uform

#endif // UNUM_UFORM_STUB_LIB_HPP
