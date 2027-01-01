#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc<2)return 77;
  try {
    std::ifstream file(argv[1]);if(!file)return 77;
    std::ostringstream text;text<<file.rdbuf();
    const auto policy=deepseek_v41_parse_draft_attention_stream_policy(text.str(),true);
    if(argc==3 && std::string_view(argv[2])=="--probe") {
      int selected,capture;std::int64_t rows;
      while(std::cin>>selected>>capture>>rows)
        std::cout<<(selected?policy:DeepseekV41DraftAttentionStreamPolicy{}).allows(rows,capture)<<'\n';
      return 0;
    }
    if(!policy.enabled() || policy.allows(1,false) || !policy.allows(64,true) ||
       policy.allows(65,true) || policy.allows(-1,true) ||
       DeepseekV41DraftAttentionStreamPolicy{}.allows(1,true) ||
       deepseek_v41_parse_draft_attention_stream_policy(text.str(),false).enabled())
      throw std::runtime_error("draft attention capture policy differs");
    int refused=0;
    for(const auto invalid:{R"({"format_version":2,"backend":"dspark_separate_qkv","capture_max_rows":64})",
                            R"({"format_version":1,"backend":"unknown"})",R"({"format_version":1})"})
      try{(void)deepseek_v41_parse_draft_attention_stream_policy(invalid,true);}catch(const std::exception&){++refused;}
    if(refused!=3)throw std::runtime_error("invalid draft attention policy accepted");
    std::cout<<"PASS draft attention default/backend/capture/row policy and three refusals\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
