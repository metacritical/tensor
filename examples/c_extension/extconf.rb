require 'mkmf'
require 'shellwords'

abort 'This example requires MRI 3.3 or newer' unless have_func('rb_ext_resolve_symbol', 'ruby.h')
local_header = File.expand_path('../../include', __dir__)
header_path = with_config('tensor-include', local_header)
$INCFLAGS << " -I#{Shellwords.escape(header_path)}"
abort 'Provide the Tensor header with --with-tensor-include=/path/to/include' unless have_header('tensor_api.h')
create_makefile('tensor_api_example')
