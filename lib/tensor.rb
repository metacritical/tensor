begin
  require "tensor_ext"
rescue LoadError => error
  # Do not conceal a missing dependency or ABI error inside an installed bundle.
  raise unless error.path == "tensor_ext"

  # Fallback for local development where the bundle lives next to the repo root
  require File.expand_path("../tensor_ext", __dir__)
end

require_relative "tensor/api"

require_relative "tensor/shape"
require_relative "tensor/array_compat"
require_relative "tensor/linear_algebra"
require_relative "tensor/mask"
