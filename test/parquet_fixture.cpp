/**
 *  @file test/parquet_fixture.cpp
 *  @author Ash Vardanian
 *  @date December 25, 2026
 *  @brief The Parquet writer of the loaders suite, a unit of its own because cuDF's headers need
 *      the wheel's own CCCL before the CUDA toolkit's.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <map>         // `std::map`, cuDF's column types by name
#include <string>      // `std::string`, cuDF's sink path
#include <string_view> // `std::string_view`
#include <vector>      // `std::vector`, the bytes cuDF reads

#include <cudf/io/json.hpp>     // `cudf::io::read_json`
#include <cudf/io/parquet.hpp>  // `cudf::io::write_parquet`
#include <cudf/table/table.hpp> // `cudf::table`

/** Write the JSON lines @p rows as the Parquet shard @p path , its @c partner_rows as
 *  @c list<int32> , or return false when cuDF raises. */
bool write_parquet_fixture(char const* path, std::string_view rows) noexcept {
    try {
        std::vector<char> const bytes(rows.begin(), rows.end()); // cuDF spans no string view
        cudf::io::source_info const source {cudf::host_span<char const> {bytes}};
        // JSON integers read as 64 bits, and a shard lists its media negatives in 32.
        cudf::io::schema_element const row {cudf::data_type {cudf::type_id::INT32}, {}};
        std::map<std::string, cudf::io::schema_element> const types {
            {"partner_rows", {cudf::data_type {cudf::type_id::LIST}, {{"element", row}}}}};
        cudf::io::table_with_metadata const decoded = cudf::io::read_json(
            cudf::io::json_reader_options::builder(source)
                .compression(cudf::io::compression_type::NONE)
                .lines(true)
                .dtypes(types)
                .build());
        cudf::io::table_input_metadata const metadata {decoded.metadata};
        cudf::io::write_parquet(
            cudf::io::parquet_writer_options::builder(cudf::io::sink_info {std::string {path}}, decoded.tbl->view())
                .metadata(metadata)
                .stats_level(cudf::io::statistics_freq::STATISTICS_COLUMN) // counts the texts' bytes
                .build());
        return true;
    }
    catch (...) {
        return false;
    }
}
