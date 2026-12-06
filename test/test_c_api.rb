require 'rbconfig'
require 'tmpdir'
require 'fileutils'

if RUBY_ENGINE != 'ruby' || Gem::Version.new(RUBY_VERSION) < Gem::Version.new('3.3')
  puts 'MRI 3.3 or later is needed for the C API test.'
  exit
end
root = File.expand_path('..', __dir__)
Dir.mktmpdir('tensor-rb-c-api-') do |directory|
  FileUtils.cp(Dir[File.join(root, 'examples', 'c_extension', '*')].select { |path| path.end_with?('.c', '.rb') }, directory)
  Dir.chdir(directory) do
    raise 'Cannot configure C API smoke extension' unless system(RbConfig.ruby, 'extconf.rb', "--with-tensor-include=#{root}/include", out: 'configure.log')
    raise 'Cannot build C API smoke extension' unless system('make', out: 'build.log')
    script = <<~'SMOKE'
      require 'tensor_api_example'
      def rejects(error)
        yield
        raise "Expected #{error}"
      rescue error
      end
      x = TensorAPIExample.construct
      raise unless TensorAPIExample.tensor?(x) && !TensorAPIExample.tensor?(Tensor.allocate) && !TensorAPIExample.tensor?(nil)
      raise unless TensorAPIExample.metadata(x) == [1, 2, 6, 24] && TensorAPIExample.dimension(x, 1) == 3
      raise unless TensorAPIExample.bytes(x).unpack('f*') == [1, 2, 3, 4, 5, 6]
      view = x.slice(axis: 0, start: 1, length: 1).permute(1, 0)
      raise unless TensorAPIExample.bytes(view).unpack('f*') == [4, 5, 6]
      raise unless TensorAPIExample.bytes(x.permute(1, 0)).unpack('f*') == [1, 4, 2, 5, 3, 6]
      empty = TensorAPIExample.empty
      raise unless empty.shape == [0, 3] && empty.dtype == 'int16' && TensorAPIExample.bytes(empty).empty?
      rejects(IndexError) { TensorAPIExample.dimension(x, 2) }
      rejects(TypeError) { TensorAPIExample.bytes('not a Tensor') }
      rejects(ArgumentError) { TensorAPIExample.short_source }
      rejects(ArgumentError) { TensorAPIExample.short_destination(x) }
    SMOKE
    raise 'C API smoke failed' unless system(RbConfig.ruby, '-I.', "-I#{root}", "-I#{root}/lib", '-e', script)
  end
end
puts 'Independent MRI C extension smoke passed.'
